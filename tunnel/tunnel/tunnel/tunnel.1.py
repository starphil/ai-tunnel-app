
import streamlit as st
import boto3
import json
from datetime import datetime
import os
import base64
from PIL import Image
import io

# Configure AWS Bedrock client
@st.cache_resource
def get_bedrock_client():
    """Create Bedrock client for eu-west-2"""
    return boto3.client(
        service_name='bedrock-runtime',
        region_name='eu-west-2'
    )

# Function to get available Claude models
def get_claude_models():
    """Returns list of Claude models with Inference Profiles"""
    return [
        # Global Inference Profiles - Best performance!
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
        # EU Inference Profiles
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
        # Direct models (fallback)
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

# Function to test and find working model
@st.cache_data(ttl=3600)
def find_working_model():
    """Test models and return the first one that works"""
    bedrock = get_bedrock_client()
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
            
            response = bedrock.invoke_model(
                modelId=model['id'],
                body=test_body
            )
            
            # Model works!
            return model
            
        except Exception:
            continue
    
    return None

# Initialize working model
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
                """)
                return None
    return st.session_state.current_model

# Function to encode image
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

# Function to get image media type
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

# Function to resize image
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

# Function to generate image
def generate_image_bedrock(prompt, style_preset="photographic", width=1024, height=1024):
    """Generate image with Stable Diffusion"""
    bedrock = get_bedrock_client()
    
    body = json.dumps({
        "text_prompts": [{"text": prompt, "weight": 1}],
        "cfg_scale": 10,
        "steps": 50,
        "seed": 0,
        "width": width,
        "height": height,
        "style_preset": style_preset
    })
    
    try:
        response = bedrock.invoke_model(
            modelId='stability.stable-diffusion-xl-v1',
            body=body,
            contentType='application/json',
            accept='application/json'
        )
        
        response_body = json.loads(response['body'].read())
        image_base64 = response_body['artifacts'][0]['base64']
        image_data = base64.b64decode(image_base64)
        image = Image.open(io.BytesIO(image_data))
        
        return image, prompt
    
    except Exception as e:
        return None, f"❌ {str(e)}"

# Function to save image
def save_generated_image(image, prompt):
    """Save generated image"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs("generated_images", exist_ok=True)
    
    filename = f"sd_{timestamp}.png"
    filepath = os.path.join("generated_images", filename)
    image.save(filepath)
    
    metadata = {
        "timestamp": timestamp,
        "prompt": prompt,
        "filename": filename
    }
    
    metadata_file = f"sd_{timestamp}.json"
    metadata_path = os.path.join("generated_images", metadata_file)
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    
    return filepath

# Function to call Claude
def call_claude(prompt, conversation_history, images=None):
    """Call Claude via Bedrock"""
    current_model = get_current_model()
    if not current_model:
        return "❌ Модель недоступна"
    
    bedrock = get_bedrock_client()
    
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
    
    # Token limits
    max_tokens = current_model.get('max_tokens', 4000)
    if current_model['version'] in ['4.5', '4.5-haiku', '3.7']:
        max_tokens = min(8000, max_tokens)
    else:
        max_tokens = min(4000, max_tokens)
    
    # ИСПРАВЛЕНО: убрали top_p
    body = json.dumps({
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": max_tokens,
        "messages": messages,
        "temperature": 0.7
    })
    
    try:
        response = bedrock.invoke_model(
            modelId=current_model['id'],
            body=body
        )
        
        response_body = json.loads(response['body'].read())
        return response_body['content'][0]['text']
    
    except bedrock.exceptions.AccessDeniedException:
        return """❌ Нет доступа
        
**Откройте:** https://eu-west-2.console.aws.amazon.com/bedrock/home?region=eu-west-2#/modelaccess

1. "Manage model access"
2. Включите Claude
3. Save & Wait 2-5 min"""
    
    except bedrock.exceptions.ThrottlingException:
        return "❌ Превышен лимит. Подождите."
    
    except bedrock.exceptions.ValidationException as e:
        return f"❌ Ошибка валидации: {str(e)}"
    
    except Exception as e:
        return f"❌ Ошибка: {str(e)}"
# Save/Load functions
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

# Main UI
def main():
    st.set_page_config(
        page_title="Claude 4.5 Global",
        page_icon="🌍",
        layout="wide"
    )
    
    st.title("🌍 Claude 4.5 + Stable Diffusion")
    st.markdown("*Global Inference Profile - Best Performance*")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Настройки")
        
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
            
            if st.button("🔄 Обновить", use_container_width=True):
                st.cache_data.clear()
                if 'current_model' in st.session_state:
                    del st.session_state.current_model
                st.rerun()
        
        with st.expander("🔧 Диагностика"):
            if st.button("Проверить все модели"):
                st.write("**Тестирование...**")
                bedrock = get_bedrock_client()
                
                for model in get_claude_models():
                    try:
                        test_body = json.dumps({
                            "anthropic_version": "bedrock-2023-05-31",
                            "max_tokens": 10,
                            "messages": [{"role": "user", "content": "Hi"}]
                        })
                        
                        bedrock.invoke_model(modelId=model['id'], body=test_body)
                        
                        if 'Global' in model.get('type', ''):
                            st.success(f"🌍 {model['name']}")
                        elif 'EU' in model.get('type', ''):
                            st.success(f"🇪🇺 {model['name']}")
                        else:
                            st.success(f"✅ {model['name']}")
                            
                    except bedrock.exceptions.AccessDeniedException:
                        st.error(f"🔒 {model['name']}")
                    except Exception as e:
                        st.warning(f"⚠️ {model['name']}: {str(e)[:40]}")
            
            st.markdown("""
            **Ссылка:**
            [Bedrock Console](https://eu-west-2.console.aws.amazon.com/bedrock/home?region=eu-west-2#/modelaccess)
            """)
        
        st.markdown("---")
        
        mode = st.radio("Режим:", ["💬 Чат", "🎨 Генерация"])
        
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
    
    else:  # Generation
        st.header("🎨 Генерация")
        
        col1, col2 = st.columns(2)
        
        with col1:
            w = st.selectbox("Ширина:", [512, 768, 1024, 1536], index=2)
            h = st.selectbox("Высота:", [512, 768, 1024, 1536], index=2)
            style = st.selectbox(
                "Стиль:",
                ["photographic", "digital-art", "anime", "fantasy-art", "cinematic"],
                index=0
            )
        
        with col2:
            st.info(f"**Stable Diffusion XL**\n{w}x{h}\n{style}")
        
        gen_prompt = st.text_area("Описание:", height=100, placeholder="Космический корабль...")
        
        if st.button("🎨 Генерировать", use_container_width=True, type="primary") and gen_prompt:
            with st.spinner("Генерация..."):
                img, result = generate_image_bedrock(gen_prompt, style_preset=style, width=w, height=h)
                
                if img:
                    st.success("✅ Готово!")
                    st.image(img, use_container_width=True)
                    
                    saved = save_generated_image(img, gen_prompt)
                    st.info(f"💾 {saved}")
                    
                    buf = io.BytesIO()
                    img.save(buf, format='PNG')
                    
                    st.download_button(
                        "⬇️ Скачать",
                        data=buf.getvalue(),
                        file_name=f"sd_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
                        mime="image/png",
                        use_container_width=True
                    )
                else:
                    st.error(result)

if __name__ == "__main__":
    main()
