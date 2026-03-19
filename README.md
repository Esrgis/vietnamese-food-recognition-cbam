# Vietnamese Food Recognition (VGG16 + CBAM)

## 🚀 Giới thiệu
Dự án sử dụng CNN (VGG16) kết hợp Attention (CBAM) để phân loại 30 món ăn Việt Nam.

## 📊 Kết quả
- Top-1 Accuracy: 65.91%
- Top-5 Accuracy: 92.54%
- CBAM giúp giảm nhiễu nền và cải thiện độ tập trung đặc trưng

## 🧠 Mô hình
- Backbone: VGG16 (pretrained ImageNet)
- Attention: CBAM (gắn sau Block 5)
- Loss: Focal Loss
- Training: 2 giai đoạn (freeze → fine-tune)

## 📸 Demo
![Data Distribution](assets/demo.png)

## ⚙️ Cài đặt
pip install -r requirements.txt

## ▶️ Sử dụng
python infer.py --image test.jpg

## 📁 Dataset
VNFoods-30 (30 lớp món ăn Việt Nam)

## 📦 Pretrained Model
Model

## ⚠️ Hạn chế
- Accuracy chưa cao
- VGG16 chưa tối ưu cho bài toán fine-grained

## 👤 Tác giả
Nguyễn Thắng