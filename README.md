
# 🎗️ Breast Cancer Prediction Using Machine Learning

## 📌 Project Overview
This project uses Machine Learning to classify breast cancer tumors as **Benign** or **Malignant** using the Support Vector Machine (SVM) algorithm.

The model is trained using the Breast Cancer Wisconsin Diagnostic Dataset from the UCI Machine Learning Repository.

## 🎯 Objectives
- Analyze breast cancer diagnostic data.
- Preprocess and standardize the dataset.
- Train an SVM classification model.
- Evaluate model performance.
- Build an interactive web application using Streamlit.

## 🛠️ Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib

## 🤖 Machine Learning Algorithm
**Support Vector Machine (SVM)**

The model uses a linear kernel to classify samples into two categories:
- Benign
- Malignant

## 📊 Model Performance
The model was evaluated using:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

Test-set accuracy from the current training run: **96%**.

## 📂 Project Structure

```text
BREAST-CANCER-PREDICTION/
│
├── app.py
├── model.py
├── requirements.txt
├── README.md
├── svm_model.pkl
├── scaler.pkl
├── confusion_matrix.png
│
└── dataset/
    ├── breast_cancer.csv
    └── wdbc.data
```

## 🚀 How to Run the Project

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Open the project folder

```bash
cd Breast-Cancer-Prediction-SVM
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the model

```bash
python model.py
```

### 5. Run the Streamlit application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## 📈 Confusion Matrix

The confusion matrix shows the model's classification results.

![Confusion Matrix](confusion_matrix.png)

## 📚 Dataset
Source: UCI Machine Learning Repository

Dataset: Breast Cancer Wisconsin (Diagnostic)

https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic

## ⚠️ Disclaimer
This project is developed for educational and machine learning demonstration purposes only. It is not a medical diagnostic tool and must not be used to make healthcare decisions.

## 👨‍💻 Author
Machine Learning Project – Breast Cancer Prediction Using SVM


