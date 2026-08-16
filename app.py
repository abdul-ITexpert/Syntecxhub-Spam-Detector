import streamlit as st
import joblib
import re


# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(
    page_title="Spam Message Detector",
    page_icon="📩",
    layout="centered"
)


# -----------------------------
# Load Model
# -----------------------------
@st.cache_resource
def load_model():
    return joblib.load("spam_classifier_pipeline.pkl")


model = load_model()


# -----------------------------
# Text Cleaning
# -----------------------------
def clean_text(text):
    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Remove email addresses
    text = re.sub(r"\S+@\S+", "", text)

    # Keep only letters and spaces
    text = re.sub(r"[^a-z\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


# -----------------------------
# UI
# -----------------------------
st.title("📩 Spam Message Detector")

st.write(
    "Enter a message below and the machine-learning model "
    "will predict whether it is **Spam** or **Ham**."
)

st.divider()


message = st.text_area(
    "Enter your message:",
    placeholder="Example: Congratulations! You have won a free prize. Claim now!",
    height=180
)


# -----------------------------
# Prediction
# -----------------------------
if st.button("🔍 Detect Message", use_container_width=True):

    if not message.strip():
        st.warning("Please enter a message first.")

    else:
        # Clean message
        cleaned_message = clean_text(message)

        # Prediction
        prediction = model.predict([cleaned_message])[0]

        # Probability
        probabilities = model.predict_proba([cleaned_message])[0]

        spam_probability = probabilities[1]
        ham_probability = probabilities[0]

        st.divider()

        if prediction == 1:
            st.error("🚨 SPAM MESSAGE")

            st.metric(
                "Spam Probability",
                f"{spam_probability * 100:.2f}%"
            )

        else:
            st.success("✅ HAM MESSAGE")

            st.metric(
                "Ham Probability",
                f"{ham_probability * 100:.2f}%"
            )

        # Show probabilities
        st.subheader("Prediction Confidence")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Ham",
                f"{ham_probability * 100:.2f}%"
            )

        with col2:
            st.metric(
                "Spam",
                f"{spam_probability * 100:.2f}%"
            )