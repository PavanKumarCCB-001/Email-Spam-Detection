# 📧 Email Spam Detector using Machine Learning

## 🚀 Overview

**Email Spam Detector** is a Machine Learning-powered web application that classifies email messages as **Spam** or **Ham (Safe)** using Natural Language Processing (NLP) techniques.

The project utilizes **TF-IDF Vectorization** and a **Linear Support Vector Machine (Linear SVM)** classifier to achieve high accuracy in spam detection. To improve interpretability, the application displays the prediction along with a confidence score and security recommendations through an interactive **Streamlit** interface.

This project demonstrates the complete Machine Learning pipeline—from data preprocessing and model training to inference and deployment.

---

## ✨ Features

* 📩 Detect whether an email is **Spam** or **Ham**
* 🧠 Machine Learning-based text classification
* 🔍 TF-IDF feature extraction
* ⚡ Linear SVM classifier with probability calibration
* 📊 Confidence score visualization
* 🛡️ Security recommendations for suspicious emails

---

## 🏗️ Project Structure

```
Email-Spam-Detection/
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   └── raw/
│       └── spam.csv
│
├── inference/
│   ├── __init__.py
│   └── predictor.py
│
├── models/
│   ├── spam_classifier.pkl
│   └── tfidf_vectorizer.pkl
│
├── preprocessing/
│   ├── __init__.py
│   └── preprocess.py
│
├── training/
│   ├── __init__.py
│   └── train_model.py
│
├── requirements.txt
└── README.md
```

---

## 🧠 Machine Learning Pipeline

### Step 1: Data Loading

The SMS Spam Collection Dataset is loaded and cleaned.

### Step 2: Text Preprocessing

* Lowercasing
* URL removal
* Special character removal
* Number removal
* Whitespace normalization

### Step 3: Feature Engineering

Text messages are converted into numerical vectors using:

* **TF-IDF Vectorizer**
* Unigrams + Bigrams
* Maximum 10,000 features

### Step 4: Model Training

The project compares multiple models:

* Naive Bayes
* Logistic Regression
* Linear SVM

The best-performing model is automatically selected based on **F1 Score**.

### Step 5: Inference

The trained model predicts whether an email is:

* ✅ HAM (Safe)
* 🚨 SPAM

along with a confidence score.

---

## 📊 Model Performance

| Metric    | Score      |
| --------- | ---------- |
| Accuracy  | **97.87%** |
| Precision | **99.10%** |
| Recall    | **83.97%** |
| F1 Score  | **90.91%** |

The Linear SVM model achieved the highest overall performance and was selected as the final classifier.

---

## 🛠️ Tech Stack

### Programming Language

* Python 3

### Machine Learning

* scikit-learn

### NLP

* TF-IDF Vectorizer

### Data Processing

* Pandas
* NumPy

### Model Serialization

* Joblib

### Frontend

* Streamlit

### Visualization

* Plotly

---

## 📂 Dataset

The project uses the **SMS Spam Collection Dataset**, a publicly available dataset containing labeled spam and legitimate messages.

Dataset classes:

* **Ham (Legitimate)**
* **Spam**

---

## ▶️ Installation

Clone the repository:

```bash
git clone https://github.com/PavanKumarCCB-001/Email-Spam-Detection.git

cd Email-Spam-Detection
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## 🏃 Train the Model

```bash
python -m training.train_model
```

This generates:

```
models/spam_classifier.pkl
models/tfidf_vectorizer.pkl
```

---

## 🌐 Run the Application

```bash
streamlit run app/streamlit_app.py
```

The application will be available at:

```
http://localhost:8501
```

---
## Screenshots

### ✅ Safe (Ham) Prediction

![Safe / Ham Prediction](SAFE.png)

### 🚨 Spam Prediction

![Spam Prediction](SPAM.png)

## 💡 Example

### Input

```
Congratulations!

You have won ₹50,000.

Click here to claim now.
```

### Output

```
Prediction: 🚨 SPAM

Confidence: 99%

Recommendation:
Do not click unknown links.
Verify sender identity.
Report suspicious emails.
```

---

## 🎯 Future Improvements

* Fine-tuned DistilBERT/BERT classifier
* Explainable AI using LIME/SHAP
* Real-time Gmail integration
---

## 👨‍💻 Author

**Pavan Kumar Gunda**

Passionate about Machine Learning, Artificial Intelligence, NLP, and Cyber Security.

---

## ⭐ If you like this project

Please consider giving it a ⭐ on GitHub!
