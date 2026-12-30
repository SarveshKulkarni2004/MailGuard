
# MailGuard - Email Spam Detection App

import streamlit as st
import joblib
import pandas as pd
import re
from pathlib import Path

# Page settings
st.set_page_config(
    page_title="MailGuard - Email Spam Detection",
    page_icon="📧"
)

st.title("📧 MailGuard - Email Spam Detection")

st.write(
    "Enter an email subject and message to check whether it is spam or legitimate."
)

# Load trained model
model_path = Path("models/spam_model.joblib")

if not model_path.exists():
    st.warning("Model not found. Please run train.py first.")
    st.stop()

model = joblib.load(model_path)


# Simple text preprocessing
def preprocess_text(text):

    text = text.lower()

    text = re.sub(r"[^a-z0-9\s]", " ", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()


# Email input
subject = st.text_input("Email Subject")

body = st.text_area(
    "Email Message",
    height=180
)


# Prediction
if st.button("Check Email"):

    email_text = subject + " " + body

    if not email_text.strip():

        st.warning("Please enter an email subject or message.")

    else:

        cleaned_text = preprocess_text(email_text)

        prediction = model.predict([cleaned_text])[0]

        st.divider()

        if prediction == "spam":

            st.error("🚨 Prediction: SPAM")

            st.write(
                "This email may contain unwanted or promotional content."
            )

        else:

            st.success("✅ Prediction: HAM (Legitimate Email)")

            st.write(
                "This email appears to be legitimate."
            )

        st.caption(
            "Machine-learning predictions are not guarantees. "
            "Always review suspicious emails carefully."
        )


# Model comparison
st.divider()

st.subheader("Model Comparison")

results_path = Path("models/model_results.csv")

if results_path.exists():

    results = pd.read_csv(results_path)

    st.dataframe(
        results,
        hide_index=True,
        use_container_width=True
    )

else:

    st.info("Run train.py to generate model comparison results.")


# Project information
st.divider()

st.subheader("About MailGuard")

st.write(
    "MailGuard uses TF-IDF text features and four machine-learning "
    "classification algorithms to identify spam and legitimate messages."
)

st.write("Best performing model: Linear SVM")
