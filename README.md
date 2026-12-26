🍎 AgroVision AI

A Deep Learning-Based System for Fruit Identification and Visual Quality Classification

AgroVision AI is a computer vision-based prototype that uses deep learning to identify fruit categories and classify their visible quality characteristics from uploaded images.

The project combines Python, PyTorch, MobileNetV3-Small, and Streamlit to demonstrate the application of artificial intelligence in preliminary fruit identification and visual quality screening.

<p align="center">
  <a href="https://agrovision-ai-imran.streamlit.app/">🚀 Live Demo</a> •
  <a href="https://github.com/Heyimrann/AgroVision-AI">💻 Source Code</a>
</p>---

📌 1. Project Overview

Fruit quality assessment plays an important role in agriculture, post-harvest management, and food supply chains. Traditional visual inspection can be subjective and may vary depending on the experience of the inspector.

AgroVision AI explores how deep learning and computer vision can analyse visible fruit characteristics from digital images.

The prototype performs two main tasks:

- Fruit Identification: Recognises the fruit category from an uploaded image.
- Visual Quality Classification: Classifies the image into dataset-defined quality categories.

The application provides a simple web interface for uploading fruit images and viewing model predictions.

🎯 2. Problem Statement

Traditional fruit inspection often depends on manual visual observation, which can be time-consuming and subjective.

An accessible image-based approach can help explore automated fruit identification and preliminary visual quality screening.

Proposed Solution: AgroVision AI uses a deep learning-based image classification model to identify fruit categories and predict dataset-defined visual quality labels through a web-based application.

🎯 3. Project Objectives

1. Develop a deep learning-based fruit identification system.
2. Recognise seven different fruit categories.
3. Classify fruit images into Good, Bad, and Mixed categories.
4. Implement a multi-output deep learning architecture.
5. Develop an interactive web application using Streamlit.
6. Demonstrate the potential of computer vision in preliminary fruit screening.

🍊 4. Supported Fruit Categories

The model is trained to recognise seven fruit categories:

No.| Fruit Category
1| Apple
2| Banana
3| Guava
4| Lemon
5| Lime
6| Orange
7| Pomegranate

Visual Quality Categories

The dataset contains three quality labels:

- 🟢 Good
- 🔴 Bad
- 🟡 Mixed

These labels represent the categories defined in the training dataset and are not certified measurements of actual fruit freshness or safety.

📊 5. Dataset Information

The project uses a fruit image dataset organised into fruit and quality categories.

Dataset Details| Count
Total Images| 19,526
Training Images| 15,620
Validation Images| 3,906
Fruit Categories| 7
Quality Categories| 3

Dataset Limitation:

The Lemon category contains only Mixed-quality examples in the available training data. Good and Bad Lemon examples are not represented. Therefore, Lemon quality classification is not independently validated across all three quality categories.

🧠 6. Model Architecture

AgroVision AI uses MobileNetV3-Small, a lightweight convolutional neural network architecture for image classification.

The model is implemented using PyTorch and contains two prediction outputs:

1. Fruit Classification Head

- Predicts the fruit category.
- Supports seven fruit classes.

2. Quality Classification Head

- Predicts the dataset-defined visual quality category.
- Supports Good, Bad, and Mixed labels.

The shared feature extraction network enables both classification tasks within one model.

Model Workflow

           Input Fruit Image
                   |
                   v
           Image Preprocessing
                   |
                   v
            MobileNetV3-Small
            Feature Extraction
                   |
           ---------------------
           |                   |
           v                   v
    Fruit Classification   Quality Classification
           |                   |
           v                   v
     Fruit Category       Quality Category
           |                   |
           ---------------------
                   |
                   v
           Prediction Display

⚙️ 7. Technology Stack

Technology| Application
Python| Core programming language
PyTorch| Deep learning framework
MobileNetV3-Small| Image feature extraction and classification
Streamlit| Web application interface
Pillow (PIL)| Image handling and processing

🖥️ 8. Application Workflow

1. Open the AgroVision AI web application.
2. Upload a fruit image.
3. The application processes the uploaded image.
4. The trained deep learning model analyses the image.
5. The system displays the predicted fruit category and visual quality label.

🚀 9. Live Application

Explore the deployed prototype:

"AgroVision AI – Open Live Application" (https://agrovision-ai-imran.streamlit.app/)

💻 10. Installation and Setup

Follow these steps to run the project locally.

Step 1: Clone the Repository

git clone https://github.com/Heyimrann/AgroVision-AI.git

Step 2: Navigate to the Project Directory

cd AgroVision-AI

Step 3: Create a Virtual Environment

python -m venv venv

Activate the environment on Windows:

venv\Scripts\activate

On Linux or macOS:

source venv/bin/activate

Step 4: Install Dependencies

pip install -r requirements.txt

Step 5: Run the Application

streamlit run app.py

The application will be accessible through the local Streamlit server.

Note: Ensure that the trained model checkpoint "agrovision_model.pth" is available at the path expected by the application.

⚠️ 11. Limitations

- Predictions depend on the training dataset and its labels.
- The model analyses visible image characteristics only.
- It does not determine internal fruit quality, chemical composition, nutritional value, food safety, or shelf life.
- Lemon quality classification is limited by the available training examples.
- Predictions may vary with lighting, background, image quality, and fruit orientation.
- The prototype should not replace expert inspection or laboratory testing.

🔮 12. Future Scope

Potential improvements include:

- Expanding the dataset with additional fruit varieties.
- Adding more balanced quality-classification examples.
- Improving model generalisation using diverse real-world images.
- Introducing confidence-based prediction warnings.
- Exploring fruit defect detection and localisation.
- Adding prediction history and downloadable reports.
- Evaluating performance using an independent external test dataset.
- Exploring mobile and edge-device deployment.

📂 13. Repository Structure

AgroVision-AI/
│
├── app.py
├── agrovision_model.pth
├── requirements.txt
├── requirements.zip
├── .devcontainer/
└── README.md

The structure above represents the current known project files. Update it if the repository structure changes.

---

📜 Project Disclaimer

AgroVision AI is an academic and experimental prototype developed to demonstrate the application of deep learning in fruit image identification and preliminary visual quality classification.

The predictions are based on patterns learned from the available dataset. They should not be considered a guarantee of fruit freshness, edibility, food safety, or internal quality.
