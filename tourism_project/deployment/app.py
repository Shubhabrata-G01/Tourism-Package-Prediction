import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(page_title="Wellness Tourism Package Predictor", page_icon="✈", layout="centered")

st.title("✈ Wellness Tourism Package Predictor")
st.write("Enter customer demographic and interaction details to predict the likelihood of purchasing the new package.")

# Path to the best model
MODEL_PATH = os.path.join(os.path.dirname(__file__), "best_model.pkl")

@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None

model = load_model()

if model is None:
    st.error(f"Model not found at '{MODEL_PATH}'. Please ensure the model artifact has been built and committed correctly.")
else:
    # 1. Interactive User Input Form
    with st.form("prediction_form"):
        st.subheader("Customer Demographics")
        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input("Age", min_value=18, max_value=100, value=35, step=1)
            gender = st.selectbox("Gender", ["Male", "Female"])
            marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced", "Unmarried"])
            occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
            designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
            monthly_income = st.number_input("Monthly Income", min_value=0, max_value=200000, value=25000, step=500)

        with col2:
            city_tier = st.selectbox("City Tier", [1, 2, 3], index=0)
            passport = st.selectbox("Passport Holder?", ["Yes", "No"], index=1)
            own_car = st.selectbox("Owns Car?", ["Yes", "No"], index=0)
            num_person_visiting = st.slider("Number of Persons Visiting", 1, 10, 3)
            num_children_visiting = st.slider("Number of Children Visiting", 0, 5, 1)
            preferred_property_star = st.slider("Preferred Property Star", 3, 5, 3)
            num_trips = st.number_input("Number of Trips Per Year", min_value=0, max_value=30, value=2, step=1)

        st.subheader("Marketing & Pitch Interaction")
        col3, col4 = st.columns(2)

        with col3:
            typeof_contact = st.selectbox("Type of Contact", ["Company Invited", "Self Enquiry"])
            product_pitched = st.selectbox("Product Pitched", ["Basic", "Deluxe", "Standard", "Super Deluxe", "King"])
            duration_of_pitch = st.number_input("Duration of Pitch (Minutes)", min_value=0, max_value=120, value=15, step=1)

        with col4:
            pitch_satisfaction = st.slider("Pitch Satisfaction Score", 1, 5, 3)
            num_followups = st.number_input("Number of Follow-ups", min_value=0, max_value=20, value=3, step=1)

        submit = st.form_submit_button("Predict Purchase Likelihood")

    if submit:
        passport_numeric = 1 if passport == "Yes" else 0
        own_car_numeric = 1 if own_car == "Yes" else 0

        input_data = pd.DataFrame([{
            "Age": age,
            "TypeofContact": typeof_contact,
            "CityTier": city_tier,
            "DurationOfPitch": duration_of_pitch,
            "Occupation": occupation,
            "Gender": gender,
            "NumberOfPersonVisiting": num_person_visiting,
            "NumberOfFollowups": num_followups,
            "ProductPitched": product_pitched,
            "PreferredPropertyStar": preferred_property_star,
            "MaritalStatus": marital_status,
            "NumberOfTrips": num_trips,
            "Passport": passport_numeric,
            "PitchSatisfactionScore": pitch_satisfaction,
            "OwnCar": own_car_numeric,
            "NumberOfChildrenVisiting": num_children_visiting,
            "Designation": designation,
            "MonthlyIncome": monthly_income
        }])

        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]
        confidence = probabilities[1] if prediction == 1 else probabilities[0]

        st.markdown("--- ")
        if prediction == 1:
            st.success(f" **Prediction: Likely to Purchase the Wellness Tourism Package!** (Confidence: {confidence * 100:.2f}%)")
        else:
            st.warning(f" **Prediction: Unlikely to Purchase the Package.** (Confidence: {confidence * 100:.2f}%)")
