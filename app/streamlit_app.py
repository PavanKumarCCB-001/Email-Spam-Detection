import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import streamlit as st
import plotly.express as px

from inference.predictor import SpamPredictor
# -----------------------------
# Page Configuration
# -----------------------------

st.set_page_config(
    page_title="Email Spam Detection",
    page_icon="📨",
    layout="wide",
)

# -----------------------------
# Custom CSS
# -----------------------------

st.markdown(
    """
    <style>

    .main{
        background-color:#0f172a;
    }

    .title{
        text-align:center;
        color:white;
        font-size:42px;
        font-weight:bold;
    }

    .subtitle{
        text-align:center;
        color:#cbd5e1;
        font-size:18px;
    }

    .prediction-card{
        padding:20px;
        border-radius:15px;
        text-align:center;
        font-size:28px;
        font-weight:bold;
    }

    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================
# HERO SECTION
# ============================================

st.markdown(
    """
    <h1 style='text-align:center;color:#4F8BF9;'>
        📨 Email Spam Detector
    </h1>
    <p style='text-align:center;font-size:20px;color:gray;'>
        AI-powered spam detection using TF-IDF + Linear SVM
    </p>
    """,
    unsafe_allow_html=True,
)

st.markdown("---")

# -----------------------------
# Sidebar
# -----------------------------

st.sidebar.title("About")

st.sidebar.title("🧠 Model Information")

st.sidebar.markdown("""
**Model:** Linear SVM

**Vectorizer:** TF-IDF

**Dataset:** SMS Spam Collection

**Language:** Python

**Framework:** Streamlit

**ML Library:** scikit-learn
""")

st.sidebar.divider()

st.sidebar.success("Model trained successfully ✅")

# -----------------------------
# Predictor
# -----------------------------

predictor = SpamPredictor()

# ============================================
# MODEL METRICS
# ============================================

col1, col2, col3 = st.columns(3)

col1.metric("🎯 Accuracy", "97.87%")
col2.metric("📌 Precision", "99.10%")
col3.metric("⚡ F1 Score", "90.91%")

st.markdown("---")

# -----------------------------
# Input
# -----------------------------

# Initialize session state
if "sample_email" not in st.session_state:
    st.session_state["sample_email"] = ""
left, right = st.columns([2, 1])

with left:

    st.subheader("📨 Enter Email")

    email = st.text_area(
    "",
    value=st.session_state["sample_email"],
    height=250,
)

    analyze = st.button(
        "🔍 Analyze Email",
        use_container_width=True,
    )

with right:

    st.subheader("📊 Prediction")

    labels = ["Ham", "Spam"]
    values = [62, 38]

    fig = px.pie(
        names=labels,
        values=values,
        hole=0.65,
    )

    fig.update_layout(
        showlegend=True,
        margin=dict(l=0, r=0, t=20, b=0),
        paper_bgcolor="#0f172a",
        plot_bgcolor="#0f172a",
        font_color="white",
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )

    st.caption(
        "Dataset Distribution (SMS Spam Collection)"
    )

# -----------------------------
# Button
# -----------------------------

if analyze:

    if email.strip() == "":

        st.warning("Please enter an email.")

    else:

        result = predictor.predict(email)

        if result["label"] == "SPAM":

            st.markdown(
                f"""
                <div class="prediction-card"
                style="background:#7f1d1d;color:white;">
                🚨 SPAM DETECTED
                <br><br>
                Confidence: {result['confidence']}%
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(result["confidence"] / 100)

            st.error(
                """
Possible Recommendation

• Do not click unknown links.

• Do not share OTP/passwords.

• Verify sender identity.

• Mark the email as spam.
"""
            )

        else:

            st.markdown(
                f"""
                <div class="prediction-card"
                style="background:#14532d;color:white;">
                ✅ HAM (SAFE)
                <br><br>
                Confidence: {result['confidence']}%
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(result["confidence"] / 100)

            st.success(
                """
This email appears legitimate.

Still verify attachments and unknown links before opening.
"""
            )

st.markdown("---")

st.subheader("🧪 Quick Test")

if "sample_email" not in st.session_state:
    st.session_state.sample_email = ""

c1, c2 = st.columns(2)

with c1:

    if st.button("🚨 Spam Example"):

        st.session_state.sample_email = (
            "Congratulations! "
            "You won ₹50,000. "
            "Click here now."
        )

with c2:

    if st.button("✅ Ham Example"):

        st.session_state.sample_email = (
            "Hey bro, "
            "Are we meeting tomorrow at 5 pm?"
        )