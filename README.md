---

# 🩺 Pneumonia Detection from Chest X-Ray using Deep Learning

A deep learning-based web application that detects Pneumonia from chest X-ray images using a Convolutional Neural Network (CNN).
The system provides prediction results, confidence scores, and generates a downloadable medical-style PDF report.

---

## 🚀 Features

* Upload Chest X-ray image
* CNN-based Pneumonia prediction
* Confidence score output
* Automated PDF medical report generation
* Basic AI chatbot assistant
* Clean Flask-based web interface

---

## 🧠 Model Overview

* **Architecture:** Convolutional Neural Network (CNN)
* **Input Size:** 224 × 224 RGB
* **Classes:**

  * NORMAL
  * PNEUMONIA
* **Framework:** TensorFlow / Keras

The model performs binary image classification on labeled chest X-ray datasets.

---

## 🛠️ Tech Stack

* Python
* Flask
* TensorFlow / Keras
* NumPy
* Matplotlib
* ReportLab (PDF generation)
* HTML / CSS / JavaScript

---

## 📂 Project Structure

```
pneumonia-detection/
│
├── app.py
├── requirements.txt
├── .gitignore
│
├── templates/
│   └── index.html
│
├── static/
│   └── chatbot.js
│
├── uploads/
└── reports/
```

---

## ⚙️ Installation

### 1️⃣ Clone Repository

```bash
git clone https://github.com/MadheshSM/pneumonia-detection-cnn.git
cd pneumonia-detection-cnn
```

### 2️⃣ Create Virtual Environment (Recommended)

```bash
python -m venv venv
venv\Scripts\activate    # Windows
```

### 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 📥 Model Setup

Download the trained model file:

```
our_model.h5
```

Place it inside the root directory of the project.

> Note: The model file is not included in this repository due to GitHub size limitations.

---

## ▶️ Run the Application

```bash
python app.py
```

Open your browser and visit:

```
http://127.0.0.1:5000
```

---

## 📄 Output

After uploading an X-ray image:

* Prediction result (NORMAL / PNEUMONIA)
* Confidence percentage
* Downloadable PDF report including:

  * Patient details
  * AI prediction
  * Embedded X-ray image
  * Confidence chart

---

## ⚠️ Disclaimer

This application is intended for educational and research purposes only.
It is not a certified medical diagnostic tool.
Always consult a licensed radiologist or healthcare professional for medical advice.

---

## 📌 Future Improvements

* Model performance optimization
* Cloud deployment
* User authentication system
* Database integration
* Improved UI/UX
* Explainable AI (Grad-CAM visualization)

---

## 👨‍💻 Author

**Madhesh S M**
MSc Data Science
AI Developer

GitHub: [https://github.com/MadheshSM](https://github.com/MadheshSM)

---
