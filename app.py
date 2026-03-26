import streamlit as st
import pickle
import numpy as np

model = pickle.load(open('model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))

st.title("Customer Segmentation App")
st.write("Enter customer details to find their segment.")

age = st.number_input("Age", min_value=18, max_value=100, value=30)
gender = st.selectbox("Gender", ["Female", "Male", "Other"])
marital_status = st.selectbox("Marital Status", ["Divorced", "Married", "Single"])
education = st.selectbox("Education Level", ["Bachelor's", "High School", "Master's", "PhD"])
geographic = st.selectbox("Geographic Information", ["Rural", "Suburban", "Urban"])
occupation = st.selectbox("Occupation", ["Employed", "Retired", "Self-Employed", "Student", "Unemployed"])
income = st.number_input("Income Level ($)", min_value=0, value=50000)
behavioral = st.selectbox("Behavioral Data", ["High", "Low", "Medium"])
purchase_history = st.selectbox("Purchase History", ["High-Value", "Low-Value", "Medium-Value"])
interactions = st.selectbox("Interactions with Customer Service", ["High", "Low", "Medium"])
insurance_owned = st.selectbox("Insurance Products Owned", ["Auto", "Health", "Home", "Life", "Travel"])
coverage = st.number_input("Coverage Amount ($)", min_value=0, value=100000)
premium = st.number_input("Premium Amount ($)", min_value=0, value=1200)
policy_type = st.selectbox("Policy Type", ["Basic", "Comprehensive", "Premium"])
preferences = st.selectbox("Customer Preferences", ["Price-Sensitive", "Quality-Focused", "Service-Oriented"])
comm_channel = st.selectbox("Preferred Communication Channel", ["Email", "In-Person", "Phone", "Social Media"])
contact_time = st.selectbox("Preferred Contact Time", ["Afternoon", "Evening", "Morning"])
language = st.selectbox("Preferred Language", ["English", "French", "German", "Spanish"])
segmentation = st.selectbox("Segmentation Group", ["Segment1", "Segment2", "Segment3", "Segment4", "Segment5"])

gender_map = {"Female": 0, "Male": 1, "Other": 2}
marital_map = {"Divorced": 0, "Married": 1, "Single": 2}
education_map = {"Bachelor's": 0, "High School": 1, "Master's": 2, "PhD": 3}
geo_map = {"Rural": 0, "Suburban": 1, "Urban": 2}
occupation_map = {"Employed": 0, "Retired": 1, "Self-Employed": 2, "Student": 3, "Unemployed": 4}
behavioral_map = {"High": 0, "Low": 1, "Medium": 2}
purchase_map = {"High-Value": 0, "Low-Value": 1, "Medium-Value": 2}
interactions_map = {"High": 0, "Low": 1, "Medium": 2}
insurance_map = {"Auto": 0, "Health": 1, "Home": 2, "Life": 3, "Travel": 4}
policy_map = {"Basic": 0, "Comprehensive": 1, "Premium": 2}
preferences_map = {"Price-Sensitive": 0, "Quality-Focused": 1, "Service-Oriented": 2}
comm_map = {"Email": 0, "In-Person": 1, "Phone": 2, "Social Media": 3}
contact_map = {"Afternoon": 0, "Evening": 1, "Morning": 2}
language_map = {"English": 0, "French": 1, "German": 2, "Spanish": 3}
seg_map = {"Segment1": 0, "Segment2": 1, "Segment3": 2, "Segment4": 3, "Segment5": 4}

if st.button("Predict Segment"):
    features = np.array([[
        age, gender_map[gender], marital_map[marital_status], education_map[education],
        geo_map[geographic], occupation_map[occupation], income, behavioral_map[behavioral],
        purchase_map[purchase_history], interactions_map[interactions], insurance_map[insurance_owned],
        coverage, premium, policy_map[policy_type], preferences_map[preferences],
        comm_map[comm_channel], contact_map[contact_time], language_map[language], seg_map[segmentation]
    ]])
    features_scaled = scaler.transform(features)
    cluster = model.predict(features_scaled)[0]
    st.success(f"Customer belongs to Cluster {cluster + 1}")
