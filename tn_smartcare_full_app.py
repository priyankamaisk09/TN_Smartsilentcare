import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="TN SMART CARE X", layout="wide")

# -----------------------------------------------------
# SIDEBAR NAVIGATION
# -----------------------------------------------------
st.sidebar.title("TN SMART CARE X")
menu = st.sidebar.radio(
    "Choose Module",
    ["📈 Patient Inflow Prediction",
     "🧠 LSIE Decision Engine",
     "🗺️ Smart Ambulance Routing"]
)

# -----------------------------------------------------
# SHARED HOSPITAL DATA
# -----------------------------------------------------
hospital_data = {
    "Hospital": ["Rajiv Gandhi GH", "OMR GH", "Kilpauk MC", "Saidapet GH"],
    "Latitude": [13.0827, 12.9230, 13.0735, 13.0123],
    "Longitude": [80.2707, 80.2261, 80.2490, 80.2235],
    "Distance_from_Tambaram": [26, 21, 24, 19],
    "Distance_from_T_Nagar": [9, 11, 8, 6],
    "Distance_from_Velachery": [13, 7, 12, 9],
    "Distance_from_Porur": [10, 14, 8, 11],
}
hosp_df = pd.DataFrame(hospital_data)

# -----------------------------------------------------
# MODULE A – PATIENT INFLOW PREDICTION
# -----------------------------------------------------
if menu == "📈 Patient Inflow Prediction":

    st.title("📈 AI Patient Inflow Prediction")

    data = {
        "hour": [8,9,10,11,12,13,14,15,16,17],
        "day": [1,2,3,4,5,6,7,1,2,3],
        "district": [1,1,1,2,2,2,3,3,3,3],
        "patients": [20,25,40,35,45,50,60,55,65,70]
    }
    df = pd.DataFrame(data)

    model = LinearRegression().fit(df[["hour","day","district"]], df["patients"])

    st.subheader("🔍 Enter Details")
    hour = st.slider("Select Hour:", 0,23,10)
    day = st.selectbox("Day of week:", [1,2,3,4,5,6,7])
    district = st.selectbox("District Code:", [1,2,3])

    pred = int(model.predict([[hour, day, district]])[0])

    st.subheader("📊 Prediction Result")
    st.metric("Expected Patient Inflow", f"{pred} patients")

    if pred < 30:
        st.success("Low Risk – Hospitals can manage.")
    elif pred < 50:
        st.warning("Medium Risk – Prepare resources.")
    else:
        st.error("High Risk Surge Expected!")

    st.line_chart(df["patients"])


# -----------------------------------------------------
# MODULE B – LSIE DECISION ENGINE
# -----------------------------------------------------
elif menu == "🧠 LSIE Decision Engine":

    st.title("🧠 LSIE Hospital Decision System")

    data = {
        "Hospital": ["Rajiv Gandhi GH", "OMR GH", "Kilpauk MC", "Saidapet GH"],
        "Total_Beds": [200,150,180,120],
        "Occupied_Beds": [160,110,150,90],
        "ICU_Beds": [20,15,18,12],
        "ICU_Occupied": [16,10,14,8],
        "Ventilators": [10,8,7,6],
        "Ventilators_Free": [3,2,2,4],
        "Distance_km": [8.5,5.2,7.0,4.5]
    }
    df = pd.DataFrame(data)

    st.subheader("🚑 Patient Condition")
    severity = st.selectbox("Severity:", ["Low","Moderate","High","Critical"])
    location = st.selectbox("Location:", ["Tambaram","T Nagar","Velachery","Porur"])

    df["Predicted_Bed_Occupancy"] = df["Occupied_Beds"] + np.random.randint(2,8,len(df))
    df["Predicted_ICU_Occupancy"] = df["ICU_Occupied"] + np.random.randint(0,3,len(df))

    def calc_lsie(row):
        load = 1 - (row["Predicted_Bed_Occupancy"] / row["Total_Beds"])
        icu = 1 - (row["Predicted_ICU_Occupancy"] / row["ICU_Beds"])
        vent = row["Ventilators_Free"] / row["Ventilators"]
        dist = 1 / row["Distance_km"]

        sev = {"Low":0.7,"Moderate":1.0,"High":1.4,"Critical":1.8}[severity]

        return round((load + icu + vent + dist) * sev, 3)

    df["LSIE_Score"] = df.apply(calc_lsie, axis=1)

    best = df.loc[df["LSIE_Score"].idxmax()]

    st.success(
        f"🏥 **Recommended Hospital: {best['Hospital']}**\n"
        f"⭐ LSIE Score: {best['LSIE_Score']}\n"
        f"📍 Distance: {best['Distance_km']} km"
    )

    st.dataframe(df)


# -----------------------------------------------------
# MODULE C – SMART AMBULANCE ROUTING
# -----------------------------------------------------
elif menu == "🗺️ Smart Ambulance Routing":

    st.title("🗺️ Smart Ambulance Routing System")

    st.subheader("🚑 Enter Patient Location")
    loc = st.selectbox("Choose Location:", ["Tambaram","T Nagar","Velachery","Porur"])

    dist_col = f"Distance_from_{loc.replace(' ','_')}"
    hosp_df["Distance"] = hosp_df[dist_col]

    best_hospital = hosp_df.loc[hosp_df["Distance"].idxmin()]

    st.success(
        f"🏥 **Nearest Hospital:** {best_hospital['Hospital']}\n"
        f"📍 Distance: {best_hospital['Distance']} km\n"
        f"⏱ Approx ETA: {round(best_hospital['Distance']/0.6,1)} minutes"
    )

    st.subheader("📊 Hospital Distance Table")
    st.dataframe(hosp_df[["Hospital","Distance"]])