import streamlit as st
import joblib
from utils.suggestions import suggestions

model = joblib.load("models/emotion_model.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

st.set_page_config(
    page_title="AI Mental Health Assistant",
    page_icon="🧠",
    layout="centered"
)

st.title("🧠 AI Mental Health Assistant")
st.markdown(
    "Analyze emotions from text and receive supportive suggestions."
)

text = st.text_area(
    "How are you feeling today?",
    height=150,
    placeholder="Example: I am feeling stressed about my exams..."
)

if st.button("Analyze Emotion"):

    if text.strip():

        text_vector = vectorizer.transform([text])

        prediction = model.predict(text_vector)[0]
        probabilities = model.predict_proba(text_vector)[0]
        confidence = max(probabilities) * 100

        st.subheader("Detected Emotion")
        st.success(prediction.capitalize())

        st.subheader("Confidence Score")
        st.progress(int(confidence))
        st.write(f"{confidence:.2f}%")

        st.subheader("Supportive Suggestion")
        st.info(
            suggestions.get(
                prediction,
                "Take care of yourself and seek support when needed."
            )
        )

    else:
        st.warning("Please enter some text.")