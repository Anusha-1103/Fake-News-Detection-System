import streamlit as st
import pickle

# Load the model and vectorizer
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# UI Layout
st.set_page_config(page_title="📰 Fake News Detector", layout="centered")
st.title("📰 Fake News Detector using ML")
st.markdown("This app predicts whether the news article you enter is *Real* or *Fake*.")

# Input text
user_input = st.text_area("Enter News Text Below:", height=200)

# Prediction button
if st.button("Detect"):
    if not user_input.strip():
        st.warning("Please enter some news text.")
    else:
        # Preprocess and predict
        transformed_input = vectorizer.transform([user_input])
        prediction = model.predict(transformed_input)[0]

        if prediction == 0:
            st.error(" his news appears to be *FAKE*.")
        else:
            st.success("This news appears to be *REAL*.")