# 🧠 Sentiment Analysis using LSTM (End-to-End NLP Project)

## 📌 Overview
This project is a deep learning-based sentiment analysis system that classifies social media / product reviews into positive or negative sentiment using a Bidirectional LSTM neural network.

The system includes full pipeline:
Data → Preprocessing → Model Training → Evaluation → Deployment (Streamlit) → Model Hosting (Hugging Face)

---

## 📊 Dataset
The dataset used is the Amazon Reviews dataset:

https://www.kaggle.com/bittlingmayer/amazonreviews

It contains large-scale labeled text reviews for binary sentiment classification.

---

## 🧠 Model Architecture

Built using TensorFlow / Keras:

- Input Layer (sequence length = 100)
- Embedding Layer (input_dim = 20000, output_dim = 128)
- Bidirectional LSTM (128 units)
- Dropout (0.5)
- Dense Output Layer (Sigmoid activation)

Final architecture:
Input → Embedding → BiLSTM → Dropout → Dense(Sigmoid)

---

## ⚙️ Training Configuration

- Loss Function: Binary Crossentropy  
- Optimizer: Adam  
- Batch Size: 128  
- Epochs: 10  
- Early Stopping: Yes (patience = 1, monitor = val_loss)

---

## 📈 Training Results

Epoch 1:
- Train Accuracy: 88.38%
- Validation Accuracy: 91.13%
- Validation Loss: 0.2222

Epoch 2:
- Train Accuracy: 92.88%
- Validation Accuracy: 91.17%
- Validation Loss: 0.2241

---

## 🚀 Model Hosting

The trained model is hosted on Hugging Face:

https://huggingface.co/tasneem33355/sentiment-lstm-model

The model can be downloaded and reused for inference.

---

## 🌐 Web App (Streamlit)

A Streamlit-based web application is built for real-time sentiment prediction.

Features:
- User text input
- Real-time prediction
- Simple UI for interaction

Run locally:

pip install -r requirements.txt
streamlit run app.py

---

## 📁 Project Structure

Sentiment-Analysis-on-Social-Media-Posts-with-LSTM/
│
├── app.py                  # Streamlit application
├── Untitled.ipynb         # Model training notebook
├── tokenizer.pkl          # Text preprocessing tokenizer
├── requirements.txt       # Dependencies
├── .gitignore
└── README.md

---

## 🧪 Tech Stack

- Python
- TensorFlow / Keras
- LSTM (Bidirectional RNN)
- NLP Preprocessing
- Streamlit
- Hugging Face Hub
- Kaggle Dataset

---

## 🔗 Links

Dataset:
https://www.kaggle.com/bittlingmayer/amazonreviews

Model:
https://huggingface.co/tasneem33355/sentiment-lstm-model

GitHub Repo:
https://github.com/tasneem33355/Sentiment-Analysis-on-Social-Media-Posts-with-LSTM

---

## 💡 Key Highlights

- End-to-end NLP pipeline (data → training → deployment)
- Bidirectional LSTM for contextual understanding
- Early stopping to prevent overfitting
- Real-time inference using Streamlit
- Model hosted and reusable via Hugging Face

---

## 🚀 Future Improvements

- Multilingual sentiment analysis (Arabic + English)
- Deploy on cloud (AWS / Hugging Face Spaces)
- Upgrade model to Transformer-based architectures (BERT)
- Improve UI/UX of Streamlit app
