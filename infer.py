import os
# --- FIX LỖI MÔI TRƯỜNG ---
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

import streamlit as st
import numpy as np
from PIL import Image

# Cấu hình trang
st.set_page_config(page_title="Food", layout="wide")


st.markdown("""
    <style>
    .result-text {
        font-size: 30px !important;
        font-weight: bold;
        color: #2e7d32; /* Màu xanh lá đậm */
        text-align: center;
        padding: 10px;
        background-color: #e8f5e9;
        border-radius: 10px;
        margin-bottom: 20px;
    }
    </style>
    """, unsafe_allow_html=True)

st.title("🍜 Demo Nhận diện Món ăn")


with st.spinner("Đang khởi động AI..."):
    try:
        import tensorflow as tf
        import keras
        from keras import layers, models, Model
        import cv2
    except Exception as e:
        st.error(f"Lỗi import: {e}")
        st.stop()

# --- CẤU HÌNH ---
MODEL_PATH = 'model/model.keras'
IMG_SIZE = (224, 224)
NUM_CLASSES = 30
CLASS_NAMES = [
    "Banh beo", "Banh bot loc", "Banh can", "Banh canh", "Banh chung",
    "Banh cuon", "Banh duc", "Banh gio", "Banh khot", "Banh mi",
    "Banh pia", "Banh tet", "Banh trang nuong", "Banh xeo", "Bun bo Hue",
    "Bun dau mam tom", "Bun mam", "Bun rieu", "Bun thit nuong", "Ca kho to",
    "Canh chua", "Cao lau", "Chao long", "Com tam", "Goi cuon",
    "Hu tieu", "Mi Quang", "Nem chua", "Pho", "Xoi xeo"
]

# --- KIẾN TRÚC MODEL (GIỮ NGUYÊN ĐỂ KHÔNG BỊ LỖI) ---
def cbam_block(x, ratio=8):
    channel = x.shape[-1]
    shared_dense_one = layers.Dense(channel//ratio, activation='relu', kernel_initializer='he_normal', use_bias=False)
    shared_dense_two = layers.Dense(channel, kernel_initializer='he_normal', use_bias=False)
    
    avg_pool = layers.GlobalAveragePooling2D()(x)    
    avg_pool = shared_dense_one(avg_pool)
    avg_pool = shared_dense_two(avg_pool)
    
    max_pool = layers.GlobalMaxPooling2D()(x)
    max_pool = shared_dense_one(max_pool)
    max_pool = shared_dense_two(max_pool)
    
    channel_att = layers.Add()([avg_pool, max_pool])
    channel_att = layers.Activation('sigmoid')(channel_att)
    x = layers.Multiply()([x, channel_att])
    
    def spatial_pool(t): return tf.reduce_mean(t, axis=-1, keepdims=True)
    def spatial_max(t): return tf.reduce_max(t, axis=-1, keepdims=True)

    avg_pool = layers.Lambda(spatial_pool)(x)
    max_pool = layers.Lambda(spatial_max)(x)
    
    concat = layers.Concatenate(axis=-1)([avg_pool, max_pool])
    spatial_att = layers.Conv2D(1, 7, padding='same', activation='sigmoid', use_bias=False)(concat)
    return layers.Multiply()([x, spatial_att])

def build_model_structure():
    base = keras.applications.VGG16(weights=None, include_top=False, input_shape=(224, 224, 3))
    base.trainable = False 
    x = base.output
    x = cbam_block(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(NUM_CLASSES, activation='softmax')(x)
    return Model(inputs=base.input, outputs=out)

@st.cache_resource
def load_my_model():
    if not os.path.exists(MODEL_PATH):
        st.error(f"❌ Không tìm thấy file {MODEL_PATH}")
        return None
    try:
        model = build_model_structure()
        model.load_weights(MODEL_PATH)
        return model
    except:
        try:
            model.load_weights(MODEL_PATH, skip_mismatch=True)
            return model
        except: return None

# --- GRAD-CAM ---
def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    try:
   
        last_conv_layer = model.get_layer(last_conv_layer_name)
    except:
        conv_layers = [l for l in model.layers if isinstance(l, keras.layers.Conv2D)]
        if not conv_layers: return None
        last_conv_layer = conv_layers[-1]

    grad_model = keras.models.Model(
        inputs=model.inputs,
        outputs=[last_conv_layer.output, model.output]
    )
    
    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]

    grads = tape.gradient(class_channel, last_conv_layer_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

def overlay_heatmap(img, heatmap, alpha=0.6): 

    heatmap = np.uint8(255 * heatmap)
    jet = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    jet = cv2.cvtColor(jet, cv2.COLOR_BGR2RGB)
    jet = cv2.resize(jet, (img.width, img.height))
    
    img_array = np.array(img)
    
   
    superimposed_img = jet * alpha + img_array * (1 - alpha * 0.5)
    
    return np.clip(superimposed_img, 0, 255).astype('uint8')

# --- GIAO DIỆN CHÍNH  ---
model = load_my_model()

if model:
    target_layer = 'block5_conv3'
    
    uploaded_file = st.file_uploader("Kéo thả ảnh vào đây để nhận diện ngay:", type=["jpg", "png", "jpeg"])
    
    if uploaded_file:
  
        image_pil = Image.open(uploaded_file).convert('RGB')
        
        # 1. Dự đoán trước
        img_resized = image_pil.resize(IMG_SIZE)
        img_array = np.array(img_resized)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = img_array / 255.0
        
        preds = model.predict(img_array)
        idx = np.argmax(preds[0])
        confidence = np.max(preds[0])
        label = CLASS_NAMES[idx]
        
        # 2. Hiển thị KẾT QUẢ Ở TRÊN CÙNG
        st.markdown(f'<div class="result-text">🎯 Kết quả: {label} ({confidence*100:.2f}%)</div>', unsafe_allow_html=True)

        # 3. Tính toán Heatmap
        heatmap = make_gradcam_heatmap(img_array, model, target_layer, idx)
        
        # 4. Hiển thị ảnh bên dưới
        col1, col2 = st.columns(2)
        
        with col1:
            st.image(image_pil, caption="Ảnh gốc", use_container_width=True)
            
        with col2:
            if heatmap is not None:
                final_img = overlay_heatmap(image_pil, heatmap)
                st.image(final_img, caption="AI Attention (Heatmap)", use_container_width=True)
            else:
                st.warning("Không thể tạo heatmap cho ảnh này.")

else:
    st.warning("Đang tải model...")