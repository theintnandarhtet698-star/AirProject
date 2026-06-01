import os
import numpy as np
import streamlit as st
import pandas as pd

import folium
from streamlit_folium import st_folium
from sklearn.ensemble import RandomForestRegressor
from sklearn.cluster import KMeans
from geopy.geocoders import Nominatim
from datetime import datetime
import requests
import matplotlib.pyplot as plt
import seaborn as sns


# --- ၁။ Configuration ---
st.set_page_config(page_title="MM Air Quality AI", layout="wide")

# API KEY (OpenWeatherMap)
API_KEY = "7f30d277e7ecff8e68e84cd2e11972f4"

if "page" not in st.session_state:
    st.session_state.page = "Home"
if "map_tile" not in st.session_state:
    st.session_state.map_tile = "OpenStreetMap"

# Custom CSS Styling
st.markdown(
    """
    <style>
    .main { background-color: #f8f9fa; }
    .stButton>button { width: 100%; border-radius: 8px; background-color: #1e3d59; color: white; height: 3.5em; font-weight: bold; }
    .hero-section { background: linear-gradient(135deg, #1e3d59 0%, #2e5a88 100%); color: white; padding: 60px; border-radius: 20px; text-align: center; }
    .predict-box { background: white; padding: 30px; border-radius: 15px; box-shadow: 0 10px 25px rgba(0,0,0,0.1); border-top: 10px solid #1e3d59; }
    .about-card { background: white; padding: 25px; border-radius: 15px; border-left: 8px solid #1e3d59; margin-bottom: 20px; box-shadow: 0 4px 12px rgba(0,0,0,0.1); height: 280px; }
    </style>
    """,
    unsafe_allow_html=True,
)


# --- ၂။ Data Loading & AI Training ---
@st.cache_resource
def load_and_train():
    file_path = "dataset/global air pollution dataset.csv"
    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
        feature_cols = ["AQI Value", "CO AQI Value", "Ozone AQI Value", "NO2 AQI Value"]
        target_col = "PM2.5 AQI Value"
        X = df[feature_cols].fillna(df[feature_cols].mean())
        y = df[target_col].fillna(df[target_col].mean())
        rf = RandomForestRegressor(n_estimators=100, random_state=42).fit(X, y)
        km = KMeans(n_clusters=3, n_init=10, random_state=42).fit(X)
        df["Cluster"] = km.labels_
        return df, rf, feature_cols
    return None, None, None


df_data, model, features = load_and_train()


# --- ၃။ Helper Function ---
def get_myanmar_weather(city_name):
    url = f"http://api.openweathermap.org/data/2.5/weather?q={city_name},MM&appid={API_KEY}&units=metric"
    try:
        res = requests.get(url).json()
        if res.get("cod") == 200:
            return res
        return None
    except:
        return None


# --- ၄။ Navigation Menu ---
c_nav_left, c_nav_right = st.columns([1, 1.5])
with c_nav_left:
    st.markdown("## 🌍 Air Pollution")
with c_nav_right:
    n1, n2, n3 = st.columns(3)
    if n1.button("🏠 Home"):
        st.session_state.page = "Home"
    if n2.button("📊 Analysis"):
        st.session_state.page = "Analysis"
    if n3.button("🔮 Predict"):
        st.session_state.page = "Predict"

st.divider()

# --- ၅။ Page Logic ---

# --- HOME PAGE ---
if st.session_state.page == "Home":
    # Hero Section
    st.markdown(
        f"""<div class='hero-section'><h1>Air Pollution Analysis System</h1>
    <p>မြန်မာနိုင်ငံ၏ လေထုအရည်အသွေးကို API ဒေတာနှင့် AI နည်းပညာသုံး၍ တိကျစွာ ခန့်မှန်းစောင့်ကြည့်ခြင်း</p>
    <p>📅 {datetime.now().strftime("%B %d, %Y")}</p></div>""",
        unsafe_allow_html=True,
    )

    st.write("## ")  # Space

    # --- ABOUT US SECTION (ပေါ်လာစေရန် ပြင်ဆင်ထားသောအပိုင်း) ---
    st.markdown("### ℹ️ About Us & Project Details")
    col_ab1, col_ab2 = st.columns(2)

    with col_ab1:
        st.markdown(
            """
            <div class='about-card'>
                <h3 style='color: #1e3d59;'>🔍 About Our Project</h3>
                <p>ဤ Project သည် <b>OpenWeatherMap API</b> မှ ရရှိသော Live Data များနှင့် <b>Random Forest Machine Learning</b> Model ကို ပေါင်းစပ်ထားပါသည်။</p>
                <p>မြန်မာနိုင်ငံအတွင်းရှိ မြို့များ၏ လေထုညစ်ညမ်းမှု (AQI) အခြေအနေကို အချိန်နှင့်တပြေးညီ သိရှိနိုင်ပြီး ကျန်းမာရေးအတွက် ကြိုတင်ပြင်ဆင်နိုင်ရန် ရည်ရွယ်ပါသည်။</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_ab2:
        st.markdown(
            """
            <div class='about-card'>
                <h3 style='color: #1e3d59;'>👥 Our Team</h3>
                <p>ကျွန်တော်တို့ အဖွဲ့သည် Data Science နှင့် AI နည်းပညာကို အသုံးပြု၍ လူမှုပတ်ဝန်းကျင် အကျိုးပြု System တစ်ခုဖန်တီးထားခြင်းဖြစ်ပါသည်။</p>
                <p><b>Group-10:</b><b> Air Pollution Analysis System</b></p>
                <p><b>Contact:</b> University of Computer Studies , Pyay ,Bago Region, Myanmar</p>
                <p><b>Data Source:</b> Kaggle Global Air Pollution Dataset</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("---")
    st.write("### 📋 Training Dataset Reference")
    if df_data is not None:
        st.dataframe(df_data.head(50), use_container_width=True)
    else:
        st.error("Dataset ကို မတွေ့ပါ။")

# --- ANALYSIS PAGE ---
elif st.session_state.page == "Analysis":
    with st.sidebar:
        st.subheader("📍 Myanmar Town Search")
        city = st.text_input("Enter Myanmar City", "Pyay")
        weather = get_myanmar_weather(city)
        if weather:
            st.success(f"📍 {city} Update")
            st.metric("Temperature", f"{weather['main']['temp']}°C")
            st.metric("Humidity", f"{weather['main']['humidity']}%")
            lat, lon = weather["coord"]["lat"], weather["coord"]["lon"]
            pollu_res = requests.get(
                f"http://api.openweathermap.org/data/2.5/air_pollution?lat={lat}&lon={lon}&appid={API_KEY}"
            ).json()
        else:
            st.error("မြန်မာနိုင်ငံက မြို့များကိုသာ ရှာပေးပါ။")
        if st.button("🛰️ Satellite"):
            st.session_state.map_tile = (
                "https://mt1.google.com/vt/lyrs=s&x={x}&y={y}&z={z}"
            )
        if st.button("🗺️ Standard"):
            st.session_state.map_tile = "OpenStreetMap"

    st.subheader(f"📊 Live Analysis for {city}")
    if weather and "list" in pollu_res:
        data = pollu_res["list"][0]
        api_aqi = data["main"]["aqi"]
        comps = data["components"]
        levels = {
            1: ("Safe (Good)", "#2ecc71", "✅"),
            2: ("Fair", "#f1c40f", "🟡"),
            3: ("Moderate", "#e67e22", "⚠️"),
            4: ("Poor", "#e74c3c", "🚨"),
            5: ("Very Poor", "#8e44ad", "🚫"),
        }
        status, color, icon = levels.get(api_aqi, ("Unknown", "#95a5a6", "❓"))

        st.markdown(
            f'<div style="background-color:{color}; padding:25px; border-radius:15px; color:white; text-align:center; margin-bottom:25px; box-shadow: 0 4px 15px rgba(0,0,0,0.1);"><h2 style="margin:0;">{icon} လေထုအခြေအနေ: {status}</h2><p>AQI Index: {api_aqi}/5</p><hr style="opacity:0.3;"><div style="display: flex; justify-content: space-around;"><div>PM2.5: {comps["pm2_5"]}</div><div>PM10: {comps["pm10"]}</div><div>NO2: {comps["no2"]}</div></div></div>',
            unsafe_allow_html=True,
        )

    c1, c2 = st.columns([1, 1.5])
    with c1:
        try:
            loc = Nominatim(user_agent="mm_air_v22").geocode(f"{city}, Myanmar")
            m = folium.Map(
                location=[loc.latitude, loc.longitude],
                zoom_start=12,
                tiles=st.session_state.map_tile,
                attr="Myanmar Air",
            )
            folium.Marker([loc.latitude, loc.longitude]).add_to(m)
            st_folium(m, height=400, use_container_width=True, key="analysis_map")
        except:
            st.warning("Map Error")
    with c2:
        if df_data is not None:
            st.markdown("#### 🧬 Dataset Distribution")
            fig, ax = plt.subplots()
            sns.scatterplot(
                data=df_data.sample(500),
                x="AQI Value",
                y="PM2.5 AQI Value",
                hue="Cluster",
                palette="viridis",
                ax=ax,
            )
            st.pyplot(fig)

# --- PREDICT PAGE ---
elif st.session_state.page == "Predict":
    st.markdown(
        "<h2 style='text-align:center;'>🔮 AI PM2.5 AQI Predictor</h2>",
        unsafe_allow_html=True,
    )
    pc1, pc2 = st.columns(2, gap="large")
    btn = False
    with pc1:
        st.markdown("<div class='predict-box'>", unsafe_allow_html=True)
        user_inputs = (
            [
                st.number_input(f"Enter {f}", value=int(df_data[f].median()))
                for f in features
            ]
            if df_data is not None
            else []
        )
        btn = st.button("Calculate Prediction 🔍")
        st.markdown("</div>", unsafe_allow_html=True)
    with pc2:
        if btn:
            prediction = float(model.predict([user_inputs]))
            color = (
                "#2ecc71"
                if prediction < 50
                else "#f39c12"
                if prediction < 100
                else "#e74c3c"
            )
            status = (
                "Safe"
                if prediction < 50
                else "Moderate"
                if prediction < 100
                else "Unhealthy"
            )
            st.markdown(
                f"<div style='background:white; padding:40px; border-radius:20px; text-align:center; border-left:15px solid {color}; box-shadow:0 10px 30px rgba(0,0,0,0.1);'><h3>AI Prediction Result</h3><h1 style='font-size:5rem; color:#1e3d59; margin:0;'>{prediction:.2f}</h1><div style='background:{color}; color:white; padding:10px; border-radius:30px; font-weight:bold; width:50%; margin:20px auto;'>{status}</div></div>",
                unsafe_allow_html=True,
            )
