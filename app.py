import streamlit as st
import pandas as pd
import joblib
import numpy as np

# -----------------------------
# Load Model Files
# -----------------------------
model = joblib.load("identity_model.pkl")
label_encoder = joblib.load("label_encoder.pkl")
feature_names = joblib.load("feature_names.pkl")

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(page_title="Instagram Fake Account Detector", layout="centered")

st.title("📱 Instagram Fake Account Detector")

st.write("Enter account details below:")

# -----------------------------
# User Inputs
# -----------------------------
followers = st.number_input("Followers", min_value=0, value=100)
following = st.number_input("Following", min_value=0, value=50)
posts = st.number_input("Posts", min_value=0, value=10)
bio = st.selectbox("Bio Present?", [0, 1])
profile_picture = st.selectbox("Profile Picture Present?", [0, 1])
external_link = st.selectbox("External Link Present?", [0, 1])
mutual_friends = st.number_input("Mutual Friends", min_value=0, value=5)
threads = st.selectbox("Threads Enabled?", [0, 1])

# -----------------------------
# Derived Features
# -----------------------------
following_followers_ratio = following / followers if followers != 0 else 0
posts_followers_ratio = posts / followers if followers != 0 else 0

# -----------------------------
# Prediction Button
# -----------------------------
if st.button("Analyze Account"):

    input_data = {
        "Followers": followers,
        "Following": following,
        "Following/Followers": following_followers_ratio,
        "Posts": posts,
        "Posts/Followers": posts_followers_ratio,
        "Bio": bio,
        "Profile Picture": profile_picture,
        "External Link": external_link,
        "Mutual Friends": mutual_friends,
        "Threads": threads
    }

    input_df = pd.DataFrame([input_data])

    # 🔥 FORCE SAME ORDER AS TRAINING
    input_df = input_df[feature_names]

    prediction = model.predict(input_df)
    prediction_label = label_encoder.inverse_transform(prediction)

    st.success(f"Prediction: {prediction_label[0]}")

    # Show Probability
    proba = model.predict_proba(input_df)
    confidence = np.max(proba) * 100

    st.info(f"Confidence: {confidence:.2f}%")