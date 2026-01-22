# SmartVision AI - Intelligent Multi-Class Object Recognition System

## 📋 Project Overview

SmartVision AI is a comprehensive computer vision platform that combines state-of-the-art deep learning models for both **image classification** and **object detection**. The system leverages transfer learning with multiple CNN architectures (VGG16, ResNet50, MobileNetV2, EfficientNetB0) and YOLOv8 for real-world applications across diverse industries.

**Project Duration:** 14 Days  
**Status:** Under Development

---

## 🎯 Problem Statement

Organizations need intelligent systems that can:
- Accurately detect and classify objects from 25 diverse categories
- Handle real-world complexity with multiple objects in single images
- Provide fast inference suitable for real-time applications
- Demonstrate reliability across different lighting conditions and contexts
- Scale efficiently for cloud-based deployment

---

## 🚀 Key Features

✅ **Transfer Learning Classification** - 4 different CNN architectures  
✅ **YOLO-based Object Detection** - Multi-object localization with bounding boxes  
✅ **Model Comparison Dashboard** - Performance metrics visualization  
✅ **Streamlit Web Application** - User-friendly multi-page interface  
✅ **Cloud Deployment** - Production-ready on Hugging Face Spaces  
✅ **Real-time Processing** - GPU-accelerated inference  

---

## 📊 25 Selected Object Classes

| Category | Classes |
|----------|---------|
| 🚗 Vehicles (6) | car, truck, bus, motorcycle, bicycle, airplane |
| 👤 Person (1) | person |
| 🚦 Outdoor (3) | traffic light, stop sign, bench |
| 🐾 Animals (6) | dog, cat, horse, bird, cow, elephant |
| 🍽️ Food & Kitchen (5) | bottle, cup, bowl, pizza, cake |
| 🪑 Furniture (4) | chair, couch, bed, potted plant |
| **Total** | **25 Classes** |

---

## 🗂️ Project Structure

```
smart vision -AI/
├── src/                           # Source code
│   ├── classification/           # Classification models
│   │   ├── vgg16.py
│   │   ├── resnet50.py
│   │   ├── mobilenet.py
│   │   └── efficientnet.py
│   ├── detection/                # Object detection
│   │   └── yolo_detector.py
│   ├── preprocessing/            # Data preprocessing
│   │   ├── data_loader.py
│   │   └── augmentation.py
│   └── inference/                # Inference pipeline
│       └── pipeline.py
├── notebooks/                     # Jupyter notebooks
│   ├── 01_EDA.ipynb
│   ├── 02_Data_Preprocessing.ipynb
│   ├── 03_Classification_Training.ipynb
│   ├── 04_Detection_Training.ipynb
│   └── 05_Model_Comparison.ipynb
├── models/                        # Trained model weights
│   ├── vgg16.h5
│   ├── resnet50.h5
│   ├── mobilenet.h5
│   ├── efficientnet.h5
│   └── yolo_weights.pt
├── config/                        # Configuration files
│   └── config.yaml
├── utils/                         # Utility functions
│   ├── logger.py
│   ├── metrics.py
│   └── visualization.py
├── data/                          # Dataset
│   ├── raw/
│   ├── processed/
│   ├── train/
│   ├── val/
│   └── test/
├── app.py                         # Main Streamlit application
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

---

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.8 or higher
- CUDA 11.8+ (for GPU support)
- 16GB RAM recommended
- Virtual environment (venv or conda)

### Step 1: Clone or Navigate to Project

```bash
cd "smart vision -AI"
```

### Step 2: Create Virtual Environment

```bash
# Using venv
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Download Dataset

The dataset preparation script will automatically download the COCO subset:

```bash
python src/preprocessing/data_loader.py
```

Or use the Colab notebook for streaming download:
🔗 [Dataset Preparation Colab](https://colab.research.google.com)

---

## 📈 Project Phases

### Phase 1: Data Preprocessing & EDA
- Load COCO dataset (25-class subset, 2,500 images)
- Exploratory Data Analysis with visualizations
- Data augmentation pipeline
- Train/Val/Test splits (70%/15%/15%)

### Phase 2: Transfer Learning - Classification
- **VGG16**: Expected 80-85% accuracy
- **ResNet50**: Expected 85-90% accuracy
- **MobileNetV2**: Expected 82-87% accuracy
- **EfficientNetB0**: Expected 88-93% accuracy

### Phase 3: Object Detection - YOLO
- YOLOv8 fine-tuning on 25 classes
- Expected mAP@0.5: 85-90%
- Expected inference speed: 30-50 FPS

### Phase 4: Model Integration & Pipeline
- End-to-end inference pipeline
- Non-Maximum Suppression (NMS)
- Confidence threshold filtering

### Phase 5: Streamlit Application
- Multi-page web interface
- Image classification and detection
- Real-time performance dashboard
- Live webcam detection (optional)

### Phase 6: Deployment
- Deploy on Hugging Face Spaces
- Optimize for cloud environment
- Testing and validation

---

## 🏃 Running the Application

### Training Models

```bash
# Train VGG16
python src/classification/vgg16.py

# Train ResNet50
python src/classification/resnet50.py

# Train YOLOv8
python src/detection/yolo_detector.py --train
```

### Run Streamlit App Locally

```bash
streamlit run app.py
```

The application will open at `http://localhost:8501`

### Run Single Page

```bash
streamlit run app.py -- --page home
```

---

## 📊 Expected Model Performance

### Classification Models

| Model | Accuracy | Inference Time | Model Size |
|-------|----------|-----------------|-----------|
| VGG16 | 80-85% | ~150ms | ~550MB |
| ResNet50 | 85-90% | ~100ms | ~100MB |
| MobileNetV2 | 82-87% | ~50ms | ~40MB |
| EfficientNetB0 | 88-93% | ~80ms | ~30MB |

### Object Detection (YOLO)

- **mAP@0.5**: 85-90%
- **mAP@0.5:0.95**: 75-85%
- **Inference Speed**: 30-50 FPS (GPU)
- **Processing Time**: <2 seconds per image

---

## 💼 Business Applications

1. **Smart Cities** - Traffic monitoring, pedestrian safety, parking management
2. **Retail** - Inventory management, customer behavior analytics, smart checkout
3. **Security** - Intrusion detection, suspicious object alerts, perimeter monitoring
4. **Wildlife** - Species identification, habitat monitoring, poaching prevention
5. **Healthcare** - Equipment tracking, PPE compliance, patient fall detection
6. **Smart Homes** - Home automation, security alerts, appliance monitoring
7. **Agriculture** - Livestock monitoring, pest detection, harvest readiness
8. **Logistics** - Package sorting, inventory tracking, quality control

---

## 🔬 Technical Stack

**Deep Learning Frameworks:**
- TensorFlow/Keras
- PyTorch
- Ultralytics YOLOv8

**Computer Vision:**
- OpenCV
- scikit-image
- PIL/Pillow

**Data Processing:**
- NumPy
- Pandas
- scikit-learn

**Web Framework:**
- Streamlit
- Plotly (visualization)

**Deployment:**
- Hugging Face Spaces
- Docker (optional)

---

## 📚 Dataset Information

**Dataset Name:** COCO 2017 - 25 Class Subset  
**Source:** Hugging Face (detection-datasets/coco)  
**Total Images:** 2,500 (100 per class)  
**Format:** JPEG (RGB color images)  
**Image Sizes:** Variable (typically 640×480 to 1920×1080)  
**Annotations:** COCO JSON format with bounding boxes  

**Key Characteristics:**
- Real-world everyday scenes
- Multiple objects per image (average 7.3)
- Diverse contexts (indoor/outdoor, poses, scales)
- Rich annotations with precise bounding boxes
- Balanced class distribution

---

## 🎯 Evaluation Metrics (Total: 100 Points)

1. **Data Preprocessing & EDA** (15 points)
   - Dataset loading and visualization (8 pts)
   - Data splitting and augmentation (7 pts)

2. **Classification Models** (30 points)
   - 4 model implementations (20 pts)
   - ≥80% accuracy on test set (10 pts)

3. **Object Detection** (25 points)
   - YOLOv8 implementation (15 pts)
   - mAP@0.5 > 75% (10 pts)

4. **Model Comparison & Analysis** (10 points)
   - Comprehensive metrics and visualizations (10 pts)

5. **Streamlit Application** (15 points)
   - Multi-page functionality (10 pts)
   - Clean UI/UX and error handling (5 pts)

6. **Deployment** (5 points)
   - Successful Hugging Face deployment (5 pts)

**Bonus Points** (up to +10):
- Real-time webcam detection (+3)
- Advanced augmentation (+2)
- Model ensemble (+3)
- Comprehensive documentation (+2)

---

## 📝 Project Guidelines

### Best Practices
✅ Follow PEP 8 code standards  
✅ Use meaningful variable and function names  
✅ Write comprehensive docstrings  
✅ Initialize Git repository with meaningful commits  
✅ Document all hyperparameters  
✅ Save model checkpoints during training  
✅ Test components individually before integration  

### Timeline
**Project Duration:** 14 days from assignment date

---

## 🔗 Useful Resources

| Topic | Link |
|-------|------|
| Dataset Preparation | [Colab Notebook](https://colab.research.google.com) |
| EDA Guide | [Exploratory Data Analysis Guide](https://example.com) |
| YOLO Documentation | [YOLOv8 Docs](https://docs.ultralytics.com/) |
| VGG16 | [VGG Documentation](https://arxiv.org/abs/1409.1556) |
| ResNet50 | [ResNet Paper](https://arxiv.org/abs/1512.03385) |
| MobileNetV2 | [MobileNet Docs](https://arxiv.org/abs/1801.04381) |
| EfficientNet | [EfficientNet Paper](https://arxiv.org/abs/1905.11946) |
| Streamlit | [Streamlit Docs](https://docs.streamlit.io/) |
| Hugging Face Spaces | [HF Spaces Guide](https://huggingface.co/spaces) |

---

## 📞 Support & Doubt Clarification

**Project Doubt Clarification Sessions:**
- **Timing:** Monday-Saturday, 3:30 PM - 4:30 PM
- **Booking:** [Form Link](https://forms.gle/)
- **Note:** Book at least 12:00 PM on the same day

**Live Evaluation Sessions:**
- **For DS/AIML:** Monday-Saturday, 5:30 PM - 7:00 PM
- **Booking:** [Evaluation Form](https://forms.gle/)
- **Note:** Forms open on Saturday (after 2 PM) and Sunday

---

## 📄 License

This project is developed as part of an educational capstone program.

---

## 👨‍💻 Authors

**Project Developed By:** [Your Name]  
**Last Updated:** January 3, 2026

---

## 🙏 Acknowledgments

- COCO Dataset by Microsoft
- Ultralytics for YOLOv8
- TensorFlow/PyTorch communities
- Hugging Face for model hosting
- Streamlit for web framework

---

**Ready to build SmartVision AI? Let's get started! 🚀**
