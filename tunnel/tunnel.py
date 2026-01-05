import streamlit as st
import boto3
import json
from datetime import datetime
import os
import base64
from PIL import Image
import io
from botocore.exceptions import ClientError, NoCredentialsError
import time


# ==================== CREDENTIALS MANAGEMENT ====================

def refresh_credentials():
    """
    Force refresh of AWS credentials and clear caches.
    For Cloud9, this will pick up new temporary credentials.
    """
    try:
        # Clear all boto3 sessions
        boto3.DEFAULT_SESSION = None
        
        # Clear Streamlit caches
        st.cache_data.clear()
        
        # Clear session state
        if 'current_model' in st.session_state:
            del st.session_state.current_model
        if 'bedrock_clients' in st.session_state:
            del st.session_state.bedrock_clients
        
        # Force new credential fetch
        session = boto3.Session()
        credentials = session.get_credentials()
        
        if credentials:
            if hasattr(credentials, 'refresh'):
                credentials.refresh()
        
        return True
        
    except Exception as e:
        st.error(f"Ошибка обновления credentials: {str(e)}")
        return False

def get_fresh_credentials():
    """Get fresh AWS credentials by creating a new session"""
    try:
        # Create new session to force credential refresh
        session = boto3.Session()
        credentials = session.get_credentials()
        
        if credentials:
            # Force refresh if method exists
            if hasattr(credentials, 'refresh'):
                credentials.refresh()
                
            # Get frozen credentials to ensure they're current
            frozen = credentials.get_frozen_credentials()
            
            return {
                'access_key': frozen.access_key,
                'secret_key': frozen.secret_key,
                'token': frozen.token
            }
        else:
            raise NoCredentialsError("No credentials found")
            
    except Exception as e:
        st.error(f"🔑 Ошибка получения credentials: {str(e)}")
        return None

def get_bedrock_client_with_retry(region_name='eu-west-2', max_retries=3):
    """
    Create Bedrock client with automatic credential refresh
    and retry on expired token
    """
    for attempt in range(max_retries):
        try:
            # Get fresh credentials for each attempt
            creds = get_fresh_credentials()
            
            if not creds:
                st.error("❌ Не удалось получить AWS credentials")
                return None
            
            # Create client with explicit credentials
            client = boto3.client(
                service_name='bedrock-runtime',
                region_name=region_name,
                aws_access_key_id=creds['access_key'],
                aws_secret_access_key=creds['secret_key'],
                aws_session_token=creds['token']
            )
            
            # Test connection - only on first attempt
            if attempt == 0:
                try:
                    sts = boto3.client(
                        'sts',
                        aws_access_key_id=creds['access_key'],
                        aws_secret_access_key=creds['secret_key'],
                        aws_session_token=creds['token']
                    )
                    sts.get_caller_identity()
                except Exception:
                    pass  # Ignore test errors
            
            return client
            
        except ClientError as e:
            error_code = e.response.get('Error', {}).get('Code', '')
            
            if error_code in ('ExpiredToken', 'ExpiredTokenException') and attempt < max_retries - 1:
                st.warning(f"⚠️ Токен истек, обновляем... (попытка {attempt + 1}/{max_retries})")
                time.sleep(1)
                continue
            else:
                raise
        
        except Exception as e:
            if attempt < max_retries - 1:
                st.warning(f"⚠️ Ошибка подключения, повтор... ({attempt + 1}/{max_retries})")
                time.sleep(1)
                continue
            else:
                st.error(f"❌ Не удалось создать Bedrock client: {str(e)}")
                return None
    
    return None

def get_bedrock_client():
    """Get Bedrock client (EU)"""
    return get_bedrock_client_with_retry(region_name='eu-west-2')

def get_bedrock_client_us_east_1():
    """Bedrock client for US-EAST-1 (Nova Canvas)"""
    return get_bedrock_client_with_retry(region_name='us-east-1')

def safe_bedrock_call(func, *args, **kwargs):
    """
    Safely call Bedrock API with automatic credential refresh
    """
    max_retries = 3
    
    for attempt in range(max_retries):
        try:
            return func(*args, **kwargs)
            
        except ClientError as e:
            error_code = e.response.get('Error', {}).get('Code', '')
            
            if error_code in ('ExpiredToken', 'ExpiredTokenException') and attempt < max_retries - 1:
                st.warning(f"⚠️ Токен истек во время запроса, обновляем... (попытка {attempt + 1}/{max_retries})")
                
                # Force credential refresh
                refresh_credentials()
                
                time.sleep(1)
                continue
            else:
                raise
        
        except Exception as e:
            if attempt < max_retries - 1:
                st.warning(f"⚠️ Ошибка, повтор... ({attempt + 1}/{max_retries})")
                time.sleep(1)
                continue
            else:
                raise
    
    raise Exception("Превышено количество попыток")

# ==================== ОСТАЛЬНЫЕ ФУНКЦИИ (БЕЗ ИЗМЕНЕНИЙ) ====================

def get_claude_models():
    """Returns list of Claude models with Inference Profiles"""
    return [
        {
            'id': 'global.anthropic.claude-sonnet-4-5-20250929-v1:0',
            'name': 'Claude Sonnet 4.5 (Global)',
            'version': '4.5',
            'max_tokens': 200000,
            'type': 'Global Inference Profile'
        },
        {
            'id': 'global.anthropic.claude-haiku-4-5-20251001-v1:0',
            'name': 'Claude Haiku 4.5 (Global - Fast)',
            'version': '4.5-haiku',
            'max_tokens': 200000,
            'type': 'Global Inference Profile'
        },
        {
            'id': 'eu.anthropic.claude-sonnet-4-5-20250929-v1:0',
            'name': 'Claude Sonnet 4.5 (EU)',
            'version': '4.5',
            'max_tokens': 200000,
            'type': 'EU Inference Profile'
        },
        {
            'id': 'eu.anthropic.claude-haiku-4-5-20251001-v1:0',
            'name': 'Claude Haiku 4.5 (EU - Fast)',
            'version': '4.5-haiku',
            'max_tokens': 200000,
            'type': 'EU Inference Profile'
        },
        {
            'id': 'anthropic.claude-sonnet-4-5-20250929-v1:0',
            'name': 'Claude Sonnet 4.5',
            'version': '4.5',
            'max_tokens': 200000,
            'type': 'Direct Model'
        },
        {
            'id': 'anthropic.claude-haiku-4-5-20251001-v1:0',
            'name': 'Claude Haiku 4.5 (Fast)',
            'version': '4.5-haiku',
            'max_tokens': 200000,
            'type': 'Direct Model'
        },
        {
            'id': 'anthropic.claude-3-7-sonnet-20250219-v1:0',
            'name': 'Claude 3.7 Sonnet',
            'version': '3.7',
            'max_tokens': 100000,
            'type': 'Direct Model'
        },
        {
            'id': 'anthropic.claude-3-sonnet-20240229-v1:0',
            'name': 'Claude 3 Sonnet',
            'version': '3.0',
            'max_tokens': 4096,
            'type': 'Direct Model'
        },
        {
            'id': 'anthropic.claude-3-haiku-20240307-v1:0',
            'name': 'Claude 3 Haiku',
            'version': '3.0-haiku',
            'max_tokens': 4096,
            'type': 'Direct Model'
        },
    ]

@st.cache_data(ttl=1800)  # Кэш на 30 минут (вместо 1 часа)
def find_working_model():
    """Test models and return the first one that works"""
    bedrock = get_bedrock_client()
    
    if bedrock is None:
        return None
    
    models = get_claude_models()
    
    for model in models:
        try:
            test_body = json.dumps({
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": 10,
                "messages": [
                    {"role": "user", "content": "Hi"}
                ]
            })
            
            # Используем safe_bedrock_call для защиты от ExpiredToken
            def test_invoke():
                return bedrock.invoke_model(
                    modelId=model['id'],
                    body=test_body
                )
            
            response = safe_bedrock_call(test_invoke)
            
            # Model works!
            return model
            
        except Exception:
            continue
    
    return None

def get_current_model():
    """Get current working model"""
    if 'current_model' not in st.session_state:
        with st.spinner("🔍 Поиск лучшей модели Claude..."):
            model = find_working_model()
            if model:
                st.session_state.current_model = model
                st.success(f"✅ {model['name']}")
            else:
                st.error("❌ Модели недоступны!")
                st.info("""
                **Запросите доступ:**
                1. https://eu-west-2.console.aws.amazon.com/bedrock/home?region=eu-west-2#/modelaccess
                2. "Manage model access"
                3. Включите Claude models
                4. Save & Wait 2-5 min
                
                **Или проверьте credentials:**
                ```bash
                aws sts get-caller-identity
                aws configure list
                ```
                """)
                return None
    return st.session_state.current_model

def encode_image(image_file):
    """Encode image to base64"""
    try:
        if isinstance(image_file, str):
            with open(image_file, "rb") as f:
                return base64.b64encode(f.read()).decode('utf-8')
        else:
            return base64.b64encode(image_file.getvalue()).decode('utf-8')
    except Exception as e:
        raise Exception(f"Ошибка: {str(e)}")

def encode_image_for_nova(image_file):
    """Encode image to base64 for Nova Canvas"""
    try:
        if isinstance(image_file, Image.Image):
            buffered = io.BytesIO()
            image_file.save(buffered, format="PNG")
            return base64.b64encode(buffered.getvalue()).decode('utf-8')
        elif isinstance(image_file, str):
            with open(image_file, "rb") as f:
                return base64.b64encode(f.read()).decode('utf-8')
        else:
            return base64.b64encode(image_file.getvalue()).decode('utf-8')
    except Exception as e:
        raise Exception(f"Ошибка кодирования: {str(e)}")

def get_image_media_type(image_file):
    """Get image media type"""
    if isinstance(image_file, str):
        ext = image_file.lower().split('.')[-1]
    else:
        ext = image_file.name.lower().split('.')[-1]
    
    return {
        'jpg': 'image/jpeg',
        'jpeg': 'image/jpeg',
        'png': 'image/png',
        'gif': 'image/gif',
        'webp': 'image/webp'
    }.get(ext, 'image/jpeg')

def resize_image_if_needed(image_file, max_size_mb=4.5):
    """Resize image if too large"""
    try:
        if isinstance(image_file, str):
            img = Image.open(image_file)
            file_size = os.path.getsize(image_file)
        else:
            img = Image.open(image_file)
            image_file.seek(0, 2)
            file_size = image_file.tell()
            image_file.seek(0)
        
        max_size_bytes = max_size_mb * 1024 * 1024
        
        if file_size > max_size_bytes:
            st.warning(f"⚠️ Сжатие ({file_size / (1024*1024):.1f}MB)...")
            
            ratio = (max_size_bytes / file_size) ** 0.5
            new_width = int(img.width * ratio)
            new_height = int(img.height * ratio)
            
            img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
            
            img_byte_arr = io.BytesIO()
            img_format = img.format or 'JPEG'
            img.save(img_byte_arr, format=img_format, quality=85, optimize=True)
            img_byte_arr.seek(0)
            
            new_size = len(img_byte_arr.getvalue())
            st.success(f"✅ {new_size / (1024*1024):.1f}MB")
            
            return img_byte_arr
        
        if hasattr(image_file, 'seek'):
            image_file.seek(0)
        
        return image_file
        
    except Exception as e:
        st.error(f"❌ {str(e)}")
        raise

def resize_image_for_nova(image_file, target_width=1024, target_height=1024):
    """Resize image to target dimensions for Nova Canvas"""
    try:
        if isinstance(image_file, str):
            img = Image.open(image_file)
        elif isinstance(image_file, Image.Image):
            img = image_file
        else:
            img = Image.open(image_file)
        
        img.thumbnail((target_width, target_height), Image.Resampling.LANCZOS)
        
        new_img = Image.new('RGB', (target_width, target_height), (255, 255, 255))
        paste_x = (target_width - img.width) // 2
        paste_y = (target_height - img.height) // 2
        new_img.paste(img, (paste_x, paste_y))
        
        return new_img
        
    except Exception as e:
        raise Exception(f"Ошибка изменения размера: {str(e)}")

def generate_image_nova_canvas(prompt, width=1024, height=1024, quality="standard", cfg_scale=7.0, seed=None):
    """Generate image with Amazon Nova Canvas 1.0"""
    bedrock = get_bedrock_client_us_east_1()
    
    if bedrock is None:
        return None, "❌ Не удалось подключиться к Bedrock (us-east-1)"
    
    body = {
        "taskType": "TEXT_IMAGE",
        "textToImageParams": {
            "text": prompt
        },
        "imageGenerationConfig": {
            "numberOfImages": 1,
            "quality": quality,
            "height": height,
            "width": width,
            "cfgScale": cfg_scale,
        }
    }
    
    if seed is not None:
        body["imageGenerationConfig"]["seed"] = seed
    
    try:
        def invoke_nova():
            return bedrock.invoke_model(
                modelId='amazon.nova-canvas-v1:0',
                body=json.dumps(body),
                contentType='application/json',
                accept='application/json'
            )
        
        response = safe_bedrock_call(invoke_nova)
        
        response_body = json.loads(response['body'].read())
        image_base64 = response_body['images'][0]
        image_data = base64.b64decode(image_base64)
        image = Image.open(io.BytesIO(image_data))
        
        return image, prompt
    
    except Exception as e:
        return None, f"❌ Ошибка Nova Canvas: {str(e)}"

def generate_image_variation_nova(
    input_image, 
    prompt="", 
    width=1024, 
    height=1024, 
    quality="standard", 
    cfg_scale=7.0, 
    seed=None,
    similarity_strength=0.7
):
    """Generate image variation with Amazon Nova Canvas 1.0"""
    bedrock = get_bedrock_client_us_east_1()
    
    if bedrock is None:
        return None, "❌ Не удалось подключиться к Bedrock (us-east-1)"
    
    try:
        resized_img = resize_image_for_nova(input_image, width, height)
        image_base64 = encode_image_for_nova(resized_img)
        
        body = {
            "taskType": "IMAGE_VARIATION",
            "imageVariationParams": {
                "images": [image_base64],
                "text": prompt if prompt else "Create a variation of this image",
                "similarityStrength": similarity_strength
            },
            "imageGenerationConfig": {
                "numberOfImages": 1,
                "quality": quality,
                "height": height,
                "width": width,
                "cfgScale": cfg_scale,
            }
        }
        
        if seed is not None:
            body["imageGenerationConfig"]["seed"] = seed
        
        def invoke_variation():
            return bedrock.invoke_model(
                modelId='amazon.nova-canvas-v1:0',
                body=json.dumps(body),
                contentType='application/json',
                accept='application/json'
            )
        
        response = safe_bedrock_call(invoke_variation)
        
        response_body = json.loads(response['body'].read())
        image_base64 = response_body['images'][0]
        image_data = base64.b64decode(image_base64)
        image = Image.open(io.BytesIO(image_data))
        
        return image, "Variation generated successfully"
    
    except Exception as e:
        return None, f"❌ Ошибка генерации вариации: {str(e)}"

def save_generated_image(image, prompt, model_name="nova"):
    """Save generated image"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs("generated_images", exist_ok=True)
    
    filename = f"{model_name}_{timestamp}.png"
    filepath = os.path.join("generated_images", filename)
    image.save(filepath)
    
    metadata = {
        "timestamp": timestamp,
        "prompt": prompt,
        "filename": filename,
        "model": model_name
    }
    
    metadata_file = f"{model_name}_{timestamp}.json"
    metadata_path = os.path.join("generated_images", metadata_file)
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    
    return filepath

def call_claude(prompt, conversation_history, images=None):
    """Call Claude via Bedrock with ExpiredToken protection"""
    current_model = get_current_model()
    if not current_model:
        return "❌ Модель недоступна"
    
    bedrock = get_bedrock_client()
    
    if bedrock is None:
        return "❌ Не удалось подключиться к Bedrock"
    
    if images and len(images) > 0:
        content = []
        
        for idx, image in enumerate(images):
            try:
                with st.spinner(f"Обработка {idx + 1}/{len(images)}..."):
                    resized_image = resize_image_if_needed(image)
                    image_base64 = encode_image(resized_image)
                    media_type = get_image_media_type(image)
                    
                    content.append({
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": image_base64
                        }
                    })
            except Exception as e:
                st.error(f"❌ Изображение {idx + 1}: {str(e)}")
                continue
        
        if not any(item['type'] == 'image' for item in content):
            return "❌ Не удалось обработать изображения"
        
        content.append({"type": "text", "text": prompt})
        messages = conversation_history + [{"role": "user", "content": content}]
    else:
        messages = conversation_history + [{"role": "user", "content": prompt}]
    
    max_tokens = current_model.get('max_tokens', 4000)
    if current_model['version'] in ['4.5', '4.5-haiku', '3.7']:
        max_tokens = min(8000, max_tokens)
    else:
        max_tokens = min(4000, max_tokens)
    
    body = json.dumps({
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": max_tokens,
        "messages": messages,
        "temperature": 0.7
    })
    
    try:
        def invoke_claude():
            return bedrock.invoke_model(
                modelId=current_model['id'],
                body=body
            )
        
        response = safe_bedrock_call(invoke_claude)
        
        response_body = json.loads(response['body'].read())
        return response_body['content'][0]['text']
    
    except ClientError as e:
        error_code = e.response.get('Error', {}).get('Code', '')
        
        if error_code == 'AccessDeniedException':
            return """❌ Нет доступа
            
**Откройте:** https://eu-west-2.console.aws.amazon.com/bedrock/home?region=eu-west-2#/modelaccess

1. "Manage model access"
2. Включите Claude
3. Save & Wait 2-5 min"""
        
        elif error_code == 'ThrottlingException':
            return "❌ Превышен лимит. Подождите."
        
        elif error_code == 'ExpiredTokenException':
            return "❌ Токен истек. Обновите страницу или перезапустите Cloud9."
        
        else:
            return f"❌ Ошибка: {error_code} - {str(e)}"
    
    except Exception as e:
        return f"❌ Ошибка: {str(e)}"

def save_conversation(conversation_history, filename=None):
    if filename is None:
        filename = f"conv_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    
    os.makedirs("saved_conversations", exist_ok=True)
    filepath = os.path.join("saved_conversations", filename)
    
    saved_history = []
    for msg in conversation_history:
        if isinstance(msg['content'], list):
            saved_content = []
            for item in msg['content']:
                if item['type'] == 'text':
                    saved_content.append(item)
                elif item['type'] == 'image':
                    saved_content.append({"type": "image", "note": "Not saved"})
            saved_history.append({"role": msg['role'], "content": saved_content})
        else:
            saved_history.append(msg)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(saved_history, f, indent=2, ensure_ascii=False)
    
    return filepath

def load_conversation(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

def get_saved_conversations():
    if not os.path.exists("saved_conversations"):
        return []
    return sorted([f for f in os.listdir("saved_conversations") if f.endswith('.json')], reverse=True)

def export_as_text(conversation_history):
    filename = f"conv_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    os.makedirs("saved_conversations", exist_ok=True)
    filepath = os.path.join("saved_conversations", filename)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(f"Conversation - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 80 + "\n\n")
        
        for msg in conversation_history:
            role = msg['role'].upper()
            content = msg['content']
            
            if isinstance(content, list):
                f.write(f"{role}:\n")
                for item in content:
                    if item['type'] == 'text':
                        f.write(f"{item['text']}\n")
                    elif item['type'] == 'image':
                        f.write("[IMAGE]\n")
                f.write("\n")
            else:
                f.write(f"{role}:\n{content}\n\n")
            
            f.write("-" * 80 + "\n\n")
    
    return filepath

def display_message_content(content):
    """Display message"""
    if isinstance(content, str):
        st.markdown(content)
    elif isinstance(content, list):
        for item in content:
            if item['type'] == 'text':
                st.markdown(item['text'])
            elif item['type'] == 'image':
                st.caption("📎 Изображение")

def get_generated_images():
    if not os.path.exists("generated_images"):
        return []
    return sorted([f for f in os.listdir("generated_images") if f.endswith('.png')], reverse=True)

# ==================== MAIN UI ====================

def main():
    st.set_page_config(
        page_title="Claude 4.5 + Nova Canvas (Fixed)",
        page_icon="🌍",
        layout="wide"
    )
    
    st.title("🌍 Claude 4.5 + 🎨 Amazon Nova Canvas")
    st.markdown("*Auto-refresh credentials for Cloud9 & expired tokens*")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Настройки")
        
        # Показываем статус credentials
        with st.expander("🔑 Credentials Status"):
            try:
                sts = boto3.client('sts')
                identity = sts.get_caller_identity()
                st.success(f"✅ Connected")
                st.code(identity['Arn'], language='text')
            except Exception as e:
                st.error(f"❌ Credentials issue: {str(e)[:100]}")
                
                if st.button("🔄 Обновить credentials"):
                    refresh_credentials()
                    st.rerun()
        
        current_model = get_current_model()
        if current_model:
            model_type = current_model.get('type', 'Model')
            
            if 'Global' in model_type:
                icon = "🌍"
            elif 'EU' in model_type:
                icon = "🇪🇺"
            else:
                icon = "📍"
            
            st.success(f"""
**{icon} {current_model['name']}**

`{current_model['id']}`

💎 **Context:** {current_model['max_tokens']:,} tokens
🔧 **Type:** {model_type}
🌍 **Region:** eu-west-2
            """)
            
            if st.button("🔄 Обновить модель", use_container_width=True):
                st.cache_data.clear()
                if 'current_model' in st.session_state:
                    del st.session_state.current_model
                refresh_credentials()
                st.rerun()
        
        with st.expander("🎨 Nova Canvas Info"):
            st.info("""
**Amazon Nova Canvas 1.0**

📍 **Region:** us-east-1
🎨 **Model ID:** amazon.nova-canvas-v1:0

**Возможности:**
- ✨ **TEXT_IMAGE**: Текст → Изображение
- 🔄 **IMAGE_VARIATION**: Вариации
- 📐 Разрешения: 512-2048px
- 🎯 Quality: standard/premium
- 🎚️ CFG Scale: 1.1-10.0
- 🌱 Seed control
- 🎭 Similarity: 0.2-1.0
            """)
        
        with st.expander("🔧 Диагностика"):
            if st.button("Проверить все модели"):
                st.write("**Тестирование...**")
                bedrock = get_bedrock_client()
                
                if bedrock is None:
                    st.error("❌ Не удалось подключиться к Bedrock")
                else:
                    for model in get_claude_models():
                        try:
                            test_body = json.dumps({
                                "anthropic_version": "bedrock-2023-05-31",
                                "max_tokens": 10,
                                "messages": [{"role": "user", "content": "Hi"}]
                            })
                            
                            def test_model():
                                return bedrock.invoke_model(modelId=model['id'], body=test_body)
                            
                            safe_bedrock_call(test_model)
                            
                            if 'Global' in model.get('type', ''):
                                st.success(f"🌍 {model['name']}")
                            elif 'EU' in model.get('type', ''):
                                st.success(f"🇪🇺 {model['name']}")
                            else:
                                st.success(f"✅ {model['name']}")
                                
                        except ClientError as e:
                            error_code = e.response.get('Error', {}).get('Code', '')
                            if error_code == 'AccessDeniedException':
                                st.error(f"🔒 {model['name']}")
                            else:
                                st.warning(f"⚠️ {model['name']}: {error_code}")
                        except Exception as e:
                            st.warning(f"⚠️ {model['name']}: {str(e)[:40]}")
            
            st.markdown("""
            **Ссылки:**
            - [Bedrock EU Console](https://eu-west-2.console.aws.amazon.com/bedrock/home?region=eu-west-2#/modelaccess)
            - [Bedrock US Console](https://us-east-1.console.aws.amazon.com/bedrock/home?region=us-east-1#/modelaccess)
            """)
        
        st.markdown("---")
        
        mode = st.radio("Режим:", ["💬 Чат", "🎨 Генерация", "🔄 Вариации"])
        
        st.markdown("---")
        
        if st.button("🗑️ Очистить", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
        
        col1, col2 = st.columns(2)
        with col1:
            if st.button("💾 JSON", use_container_width=True):
                if st.session_state.get('messages'):
                    save_conversation(st.session_state.messages)
                    st.success("✅")
        
        with col2:
            if st.button("📄 TXT", use_container_width=True):
                if st.session_state.get('messages'):
                    export_as_text(st.session_state.messages)
                    st.success("✅")
        
        st.markdown("---")
        
        saved = get_saved_conversations()
        if saved:
            st.header("📂 Сохраненные")
            sel = st.selectbox("", [""] + saved[:5], format_func=lambda x: x[:20] if x else "...")
            
            if sel:
                col1, col2 = st.columns(2)
                with col1:
                    if st.button("📥"):
                        st.session_state.messages = load_conversation(os.path.join("saved_conversations", sel))
                        st.rerun()
                with col2:
                    if st.button("🗑️"):
                        os.remove(os.path.join("saved_conversations", sel))
                        st.rerun()
        
        st.markdown("---")
        
        if st.session_state.get('messages'):
            u = len([m for m in st.session_state.messages if m['role'] == 'user'])
            a = len([m for m in st.session_state.messages if m['role'] == 'assistant'])
            st.metric("Сообщений", u)
            st.metric("Ответов", a)
    
    # Initialize
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    # Main
    if mode == "💬 Чат":
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                display_message_content(msg["content"])
        
        st.markdown("---")
        
        uploaded = st.file_uploader(
            "📎 Изображения",
            type=['png', 'jpg', 'jpeg', 'gif', 'webp'],
            accept_multiple_files=True
        )
        
        current_imgs = []
        if uploaded:
            cols = st.columns(min(len(uploaded), 4))
            for idx, f in enumerate(uploaded):
                with cols[idx % 4]:
                    st.image(f, width=100)
                    current_imgs.append(f)
        
        if prompt := st.chat_input("Сообщение..."):
            if current_imgs:
                user_content = []
                
                for img in current_imgs:
                    try:
                        resized = resize_image_if_needed(img)
                        img_b64 = encode_image(resized)
                        media = get_image_media_type(img)
                        
                        user_content.append({
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media,
                                "data": img_b64
                            }
                        })
                    except Exception as e:
                        st.error(f"Ошибка: {str(e)}")
                
                user_content.append({"type": "text", "text": prompt})
                st.session_state.messages.append({"role": "user", "content": user_content})
                
                with st.chat_message("user"):
                    cols = st.columns(min(len(current_imgs), 3))
                    for idx, img in enumerate(current_imgs):
                        with cols[idx % 3]:
                            st.image(img, width=150)
                    st.markdown(prompt)
            else:
                st.session_state.messages.append({"role": "user", "content": prompt})
                with st.chat_message("user"):
                    st.markdown(prompt)
            
            with st.chat_message("assistant"):
                with st.spinner("Думаю..."):
                    response = call_claude(
                        prompt,
                        st.session_state.messages[:-1],
                        images=current_imgs if current_imgs else None
                    )
                    st.markdown(response)
            
            st.session_state.messages.append({"role": "assistant", "content": response})
            st.rerun()
    
    elif mode == "🎨 Генерация":
        st.header("🎨 Amazon Nova Canvas - Text to Image")
        
        col1, col2 = st.columns(2)
        
        with col1:
            w = st.selectbox("Ширина:", [512, 768, 1024, 1280, 1536, 2048], index=2)
            h = st.selectbox("Высота:", [512, 768, 1024, 1280, 1536, 2048], index=2)
            quality = st.selectbox("Качество:", ["standard", "premium"], index=0)
        
        with col2:
            cfg_scale = st.slider("CFG Scale:", 1.1, 10.0, 7.0, 0.1)
            use_seed = st.checkbox("Использовать seed")
            seed = None
            if use_seed:
                seed = st.number_input("Seed:", 0, 2147483647, 42)
            
            st.info(f"""
**Amazon Nova Canvas**
📐 {w}x{h}
🎨 {quality.title()}
🎚️ CFG: {cfg_scale}
🌱 Seed: {seed if seed else 'Random'}
🌍 us-east-1
            """)
        
        gen_prompt = st.text_area(
            "Описание:", 
            height=100, 
            placeholder="A beautiful landscape with mountains and a lake at sunset..."
        )
        
        if st.button("🎨 Генерировать", use_container_width=True, type="primary") and gen_prompt:
            with st.spinner("🎨 Nova Canvas генерирует изображение..."):
                img, result = generate_image_nova_canvas(
                    gen_prompt, 
                    width=w, 
                    height=h,
                    quality=quality,
                    cfg_scale=cfg_scale,
                    seed=seed
                )
                
                if img:
                    st.success("✅ Готово!")
                    st.image(img, use_container_width=True)
                    
                    saved = save_generated_image(img, gen_prompt, model_name="nova_canvas")
                    st.info(f"💾 {saved}")
                    
                    buf = io.BytesIO()
                    img.save(buf, format='PNG')
                    
                    st.download_button(
                        "⬇️ Скачать PNG",
                        data=buf.getvalue(),
                        file_name=f"nova_canvas_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
                        mime="image/png",
                        use_container_width=True
                    )
                    
                    with st.expander("📊 Метаданные"):
                        st.json({
                            "model": "amazon.nova-canvas-v1:0",
                            "region": "us-east-1",
                            "task": "TEXT_IMAGE",
                            "prompt": gen_prompt,
                            "width": w,
                            "height": h,
                            "quality": quality,
                            "cfg_scale": cfg_scale,
                            "seed": seed,
                            "timestamp": datetime.now().isoformat()
                        })
                else:
                    st.error(result)
        
        st.markdown("---")
        st.subheader("📂 Последние изображения")
        
        images = get_generated_images()
        if images:
            cols = st.columns(4)
            for idx, img_file in enumerate(images[:8]):
                with cols[idx % 4]:
                    img_path = os.path.join("generated_images", img_file)
                    st.image(img_path, use_container_width=True)
                    st.caption(img_file[:20])
    
    else:  # Image Variations
        st.header("🔄 Amazon Nova Canvas - Image Variations")
        
        st.info("""
**Загрузите изображение**, чтобы создать его вариации с помощью Nova Canvas.
Вы можете добавить текстовое описание желаемых изменений.
        """)
        
        uploaded_img = st.file_uploader(
            "📤 Загрузить изображение",
            type=['png', 'jpg', 'jpeg', 'webp'],
            help="Поддерживаются: PNG, JPG, JPEG, WebP"
        )
        
        if uploaded_img:
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.subheader("📷 Оригинал")
                st.image(uploaded_img, use_container_width=True)
            
            with col2:
                st.subheader("⚙️ Настройки")
                
                w = st.selectbox("Ширина:", [512, 768, 1024, 1280, 1536], index=2, key="var_w")
                h = st.selectbox("Высота:", [512, 768, 1024, 1280, 1536], index=2, key="var_h")
                
                similarity = st.slider(
                    "Схожесть с оригиналом:", 
                    0.2, 1.0, 0.7, 0.1,
                    help="Выше = больше похоже на оригинал"
                )
                
                quality = st.selectbox("Качество:", ["standard", "premium"], index=0, key="var_quality")
                cfg_scale = st.slider("CFG Scale:", 1.1, 10.0, 7.0, 0.1, key="var_cfg")
                
                use_seed = st.checkbox("Использовать seed", key="var_seed_check")
                seed = None
                if use_seed:
                    seed = st.number_input("Seed:", 0, 2147483647, 42, key="var_seed")
                
                st.info(f"""
**Параметры:**
📐 {w}x{h}
🎭 Similarity: {similarity}
🎨 {quality.title()}
🎚️ CFG: {cfg_scale}
🌱 Seed: {seed if seed else 'Random'}
                """)
            
            variation_prompt = st.text_area(
                "📝 Описание изменений (опционально):",
                height=100,
                placeholder="Make it more colorful, add sunset lighting, change style to watercolor...",
                help="Опишите, какие изменения вы хотите внести"
            )
            
            col1, col2, col3 = st.columns([1, 1, 1])
            
            with col2:
                if st.button("🔄 Создать вариацию", use_container_width=True, type="primary"):
                    with st.spinner("🎨 Генерация вариации..."):
                        var_img, result = generate_image_variation_nova(
                            uploaded_img,
                            prompt=variation_prompt,
                            width=w,
                            height=h,
                            quality=quality,
                            cfg_scale=cfg_scale,
                            seed=seed,
                            similarity_strength=similarity
                        )
                        
                        if var_img:
                            st.success("✅ Вариация создана!")
                            
                            col1, col2 = st.columns(2)
                            with col1:
                                st.subheader("📷 Оригинал")
                                st.image(uploaded_img, use_container_width=True)
                            
                            with col2:
                                st.subheader("✨ Вариация")
                                st.image(var_img, use_container_width=True)
                            
                            saved = save_generated_image(
                                var_img, 
                                f"Variation: {variation_prompt}" if variation_prompt else "Image variation",
                                model_name="nova_variation"
                            )
                            st.info(f"💾 Сохранено: {saved}")
                            
                            buf = io.BytesIO()
                            var_img.save(buf, format='PNG')
                            
                            st.download_button(
                                "⬇️ Скачать вариацию",
                                data=buf.getvalue(),
                                file_name=f"nova_variation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
                                mime="image/png",
                                use_container_width=True
                            )
                            
                            with st.expander("📊 Метаданные"):
                                st.json({
                                    "model": "amazon.nova-canvas-v1:0",
                                    "region": "us-east-1",
                                    "task": "IMAGE_VARIATION",
                                    "prompt": variation_prompt,
                                    "width": w,
                                    "height": h,
                                    "quality": quality,
                                    "cfg_scale": cfg_scale,
                                    "similarity_strength": similarity,
                                    "seed": seed,
                                    "timestamp": datetime.now().isoformat()
                                })
                        else:
                            st.error(result)
        
        else:
            st.warning("👆 Загрузите изображение, чтобы начать")
        
        st.markdown("---")
        st.subheader("📂 Последние вариации")
        
        images = get_generated_images()
        variation_images = [img for img in images if 'variation' in img.lower()]
        
        if variation_images:
            cols = st.columns(4)
            for idx, img_file in enumerate(variation_images[:8]):
                with cols[idx % 4]:
                    img_path = os.path.join("generated_images", img_file)
                    st.image(img_path, use_container_width=True)
                    st.caption(img_file[:25])
        else:
            st.info("Вариации еще не создавались")

if __name__ == "__main__":
    main()
