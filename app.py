import streamlit as st
from streamlit_option_menu import option_menu
from streamlit_lottie import st_lottie
import pandas as pd
import numpy as np
import os
import requests
import json
import hashlib
import joblib
from PIL import Image, ImageOps
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

models_dir = "./trained model files"

# Load saved models/encoders
xgb_model = joblib.load(os.path.join(models_dir,"rf_model.pkl"))
ohe = joblib.load(os.path.join(models_dir,"ohe_encoder.pkl"))
ordinal = joblib.load(os.path.join(models_dir,"ordinal_encoder.pkl"))
scaler = joblib.load(os.path.join(models_dir,"scaler.pkl"))
label_encoder = joblib.load(os.path.join(models_dir,"label_encoder.pkl"))

# Column definitions
onehot_cols = ['Ethnicity']
ordinal_cols = ['Gender', 'EducationLevel', 'Smoking', 'PetAllergy',
                'FamilyHistoryAsthma', 'HistoryOfAllergies', 'Eczema', 
                'HayFever', 'GastroesophagealReflux', 'Wheezing', 
                'ShortnessOfBreath', 'ChestTightness', 'Coughing', 
                'NighttimeSymptoms', 'ExerciseInduced']
scaling_cols = ['Age', 'BMI', 'PhysicalActivity', 'DietQuality', 
                'SleepQuality', 'PollutionExposure', 'PollenExposure', 
                'DustExposure', 'LungFunctionFEV1', 'LungFunctionFVC']

# Final selected features
final_selected_features = [
    'LungFunctionFEV1', 'ExerciseInduced', 'LungFunctionFVC',
    'Ethnicity_African American', 'Ethnicity_Asian', 'Ethnicity_Caucasian', 'Ethnicity_Other',
    'ChestTightness', 'Wheezing', 'HayFever',
    'Gender', 'EducationLevel', 'Age'
]

# ----------------- Lottie Load -------------- #
def load_lottieurl(url: str):
    r = requests.get(url)
    if r.status_code != 200:
        return None
    return r.json()



lottie_animation = load_lottieurl("https://lottie.host/cf845ef9-c6e4-489a-ab30-644975490bbc/nNdndKbL7v.json")
login_lottie = load_lottieurl("https://lottie.host/7896e1ee-9aac-4c64-bb65-423d1f596968/ZMPMLQAkZr.json")


# --------------------------------------------------------------------------------- #

# Users Data

USERS_FILE = "users.json"

def load_users():
    if not os.path.exists(USERS_FILE):
        return {}
    with open(USERS_FILE, "r") as f:
        return json.load(f)

def save_users(users):
    with open(USERS_FILE, "w") as f:
        json.dump(users, f)

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def signup(username, password):
    users = load_users()
    if username in users:
        return False, "Username already exists."
    users[username] = hash_password(password)
    save_users(users)
    return True, "Signup successful! Please log in."

def login(username, password):
    users = load_users()
    if username in users and users[username] == hash_password(password):
        return True
    return False

# ----------------- Streamlit UI ----------------- #
st.set_page_config(
    page_title="Asthma Diagnosis",
    page_icon="🫁",
    layout="wide"
)


st.title("Asthma Diagnosis Prediction App")


if "user" not in st.session_state:
    menu = option_menu(menu_title=None, options=['Home', 'SignUp', 'Login'], 
                    icons=['house', 'box-arrow-in-down', 'box-arrow-in-left'], orientation='horizontal')


    if menu == "Home":

        col1, col2 = st.columns([1,0.75])
        with col2:
            st_lottie(lottie_animation, speed=1, width=500, height=400, loop=True, quality="high")
        with col1:
            st.markdown("""
            # 🫁 **Welcome to Asthma Care Assistant**

            Asthma is a **chronic condition** affecting the airways, making it hard to breathe when triggered. It can cause symptoms like:

            - Coughing
            - Wheezing
            - Shortness of breath
            - Chest tightness

            Asthma can be managed effectively with **proper monitoring, medication, and lifestyle adjustments**.

            ---

            ## **What You Will Learn Here:**

            ✅ Understand **asthma triggers** (allergens, pollution, exercise, etc.)  
            ✅ Learn **early warning signs** and when to seek help  
            ✅ Track your symptoms and **monitor your control**  
            ✅ Get guidance on **preventive measures** to reduce attacks  
            ✅ Access **resources for better asthma management**

            ---

            ## **Why Asthma Awareness Matters?**

            - Asthma affects **over 300 million people worldwide**.
            - Proper management can **prevent severe attacks**.
            - Early detection and consistent care reduce **hospital visits and complications**.

            ---

            ## **Explore Our Features:**

            🌿 **Educational Sections:** Learn about asthma in simple terms  
            📊 **Symptom Tracker:** Monitor your breathing and triggers  
            💊 **Medication Reminders:** Stay on track with your care plan  
            📈 **Reports:** Share your progress with your doctor

            ---

            Together, we can make asthma management **easier and empowering** for you and your family.
            """)


    elif menu == "SignUp":
        st.subheader("Create a new account")
        new_user = st.text_input("Username")
        new_pass = st.text_input("Password", type="password")
        if st.button("Sign Up"):
            if not new_user or not new_pass:
                st.warning("Please enter both username and password.")
            else:
                ok, msg = signup(new_user, new_pass)
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)
    elif menu == "Login":
        col1, col2, col3 = st.columns([2, 1, 2])

        with col2:
            st_lottie(login_lottie, speed=1, width=250, height=250, loop=True, quality="high")


        col1, col2, col3 = st.columns([1,3,1])
        with col2:
            st.subheader("Login to your account")
            user = st.text_input("Username")
            passwd = st.text_input("Password", type="password")
            if st.button("Login"):
                if login(user, passwd):
                    st.success(f"Welcome, {user}!")
                    st.session_state["user"] = user
                    st.rerun()
                else:
                    st.error("Invalid username or password.")
    st.stop()

else:
    st.sidebar.success(f"Logged in as: {st.session_state['user']}")
    if st.sidebar.button("⬅️ Logout"):
        del st.session_state["user"]
        st.rerun()
# Collect user input
def user_input_features():
    st.subheader("Enter Patient Details")

    input_dict = {}
    
    col1, col2 = st.columns(2, gap="medium")
    # Numerical features
    with col1:
        for col in scaling_cols[::2]:
            input_dict[col] = st.number_input(f"{col}", step=0.1, format="%.0f")
    with col2:
        for col in scaling_cols[1::2]:
            input_dict[col] = st.number_input(f"{col}", step=0.1, format="%.2f")

    # Ordinal features

    col1, col2 = st.columns(2, gap="medium")
    with col1:
        for col in ordinal_cols[::2]:
            input_dict[col] = st.radio(col, ordinal.categories_[ordinal_cols.index(col)], horizontal=True)
    with col2:
        for col in ordinal_cols[1::2]:
            input_dict[col] = st.radio(col, ordinal.categories_[ordinal_cols.index(col)], horizontal=True)
    
        input_dict['Ethnicity'] = st.selectbox("Ethnicity", ohe.categories_[0])

    return pd.DataFrame([input_dict])

input_df = user_input_features()

if st.button("Predict"):
    try:
        # 1. Encoding
        encoded_ohe = pd.DataFrame(ohe.transform(input_df[onehot_cols]), 
                                   columns=ohe.get_feature_names_out(onehot_cols))
        
        encoded_ordinal = pd.DataFrame(ordinal.transform(input_df[ordinal_cols]), 
                                       columns=ordinal_cols)
        
        # 2. Scaling
        scaled = pd.DataFrame(scaler.transform(input_df[scaling_cols]), 
                              columns=scaling_cols)
        
        # 3. Combine
        processed_input = pd.concat([scaled, encoded_ohe, encoded_ordinal], axis=1)

        # 4. Select features
        processed_input = processed_input[final_selected_features]

        # 5. Prediction
        prediction = xgb_model.predict(processed_input)[0]
        pred_label = label_encoder.inverse_transform([prediction])[0]

        st.markdown(
            f"<div style='background-color:#e8f5e9; padding:20px; border-radius:10px; text-align:center;'>"
            f"<span style='font-size:48px;'>📋</span><br>"
            f"<span style='font-size:24px; color:#2e7d32; font-weight:bold;'>Diagnosed:</span><br>"
            f"<span style='font-size:28px; color:#1b5e20; font-weight:bold;'>{pred_label}</span>"
            f"</div>",
            unsafe_allow_html=True
        )

    except Exception as e:
        st.error(f"Error: {e}")
