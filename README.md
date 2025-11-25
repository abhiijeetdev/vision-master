🎯 Vision Master — Scene Classification using ResNet-18
Built by Abhijeet (2025) | Powered by PyTorch, CUDA, and your RTX 3060 ⚡
<br> <p align="center"> <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white"> <img src="https://img.shields.io/badge/CUDA-12.1-green?style=for-the-badge&logo=nvidia"> <img src="https://img.shields.io/badge/Deep%20Learning-Vision%20Model-blue?style=for-the-badge"> <img src="https://img.shields.io/badge/Status-Production%20Ready-brightgreen?style=for-the-badge"> </p>
🧠 Overview

Vision Master is a high-performance scene classification model trained using Transfer Learning on ResNet-18, fine-tuned on the Intel Image Dataset.

The model predicts 6 scene categories with over 94% accuracy:

🏙️ Buildings
🌲 Forest
❄️ Glacier
⛰️ Mountain
🌊 Sea
🛣️ Street

Includes:
✔ Training pipeline
✔ Evaluation scripts
✔ Visualization graphs
✔ Model weights
✔ Custom prediction tool

Perfect for ML portfolios, real-time classification demos, and CV feature extraction projects.

📦 Dataset

This project uses the Intel Image Classification Dataset containing 25k+ labeled images across six scene categories.

📌 Dataset Source (Kaggle):
👉 https://www.kaggle.com/puneet6060/intel-image-classification

Credits to Puneet6060 (dataset creator).

🚀 Features

⚡ GPU-accelerated training (CUDA 12.1)

🧠 ResNet-18 Transfer Learning

📊 Automatic training visualizations

🧪 Evaluation & confusion matrix tools

📁 Clean project structure

🔍 Custom image prediction

🎯 94%+ accuracy on validation set

🏗️ Model Architecture

Backbone: ResNet-18 (ImageNet pretrained)

Loss: CrossEntropy

Optimizer: Adam

LR Scheduler: StepLR

Epochs: 20

Batch Size: 32

Device: CUDA / CPU fallback

📁 Project Structure
vision-master/
│── train.py               # Train model
│── eval_model.py          # Evaluate model on test set
│── predict_image.py        # Predict a custom image
│── analyze_model.py        # Confusion matrix & per-class accuracy
│── visualize_training.py   # Loss/accuracy graphs
│── data/                   # Dataset (ignored in .gitignore)
│── models/                 # Saved weights + plots
│── custom/                 # Your test images
│── requirements.txt        # Dependencies
│── README.md               # Project documentation

📊 Training Visualizations
📉 Loss Curve

📈 Accuracy Curve

🧩 Confusion Matrix

🎯 Per-Class Accuracy

🏆 Model Performance (Final)
Metric	Value
Best Validation Accuracy	⭐ 94.40%
Epochs	20
Model	ResNet-18
GPU	RTX 3060
Per-Class Accuracy

🏙 Buildings — 95.65%

🌲 Forest — 99.58%

❄ Glacier — 90.24%

⛰ Mountain — 90.29%

🌊 Sea — 98.24%

🛣 Street — 93.41%

⚙️ Installation
1️⃣ Clone
git clone https://github.com/abhiijeetdev/vision-master.git
cd vision-master

2️⃣ Setup Virtual Environment
python3 -m venv venv
source venv/bin/activate

3️⃣ Install Dependencies
pip install -r requirements.txt

🏋️ Train the Model
python train.py


Outputs saved to models/.

🧪 Evaluate
python eval_model.py

🖼 Predict a Custom Image

Place your image inside custom/:

python predict_image.py custom/your_image.jpg

👨‍💻 Author

Created by: Abhijeet (2025)
Focused on AI/ML, Computer Vision, and high-performance GPU models.
Working on Linux + CUDA + Deep Learning engineering.

⭐ Acknowledgements

Intel Image Classification Dataset

PyTorch & TorchVision teams

Community open-source contributors

NVIDIA RTX 3060 (for going Ultra Instinct ⚡🔥)

💫 Support

If this project helped you, consider giving it a ⭐ on GitHub — it boosts your portfolio.
