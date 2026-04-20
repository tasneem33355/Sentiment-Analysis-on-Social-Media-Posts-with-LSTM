import streamlit as st
import pickle
import re
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import tensorflow as tf

model = tf.keras.models.load_model(
    "sentiment_model.h5",
    compile=False
)

with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text

def predict_sentiment(text):
    text = preprocess(text)
    seq = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(seq, maxlen=100)
    pred = model.predict(padded)[0][0]
    if pred > 0.5:
        return "Positive"
    else:
        return "Negative"

st.title("Sentiment Analysis App")

user_input = st.text_area("Enter your text")

if st.button("Predict"):
    result = predict_sentiment(user_input)
    st.write("Sentiment:", result)