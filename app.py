import joblib
import pandas as pd
import streamlit as st
from preprocessing import clean_data

st.set_page_config(page_title="Car Price Predictor", page_icon="🚗", layout="centered")

# ---------- colourful cream design ----------
st.markdown("""
<style>
.stApp, [data-testid="stHeader"] { background: #fff8e7; }
.stApp p, .stApp label { color: #2d2a4a; }
h1 {
    background: linear-gradient(90deg, #ff6b6b, #ff9f1c, #2ec4b6, #7b2cbf);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-align: center;
}
h3 { color: #7b2cbf !important; }
[data-testid="stForm"] {
    background: #ffffff;
    border: 3px solid #2ec4b6;
    border-radius: 18px;
    padding: 20px;
}
[data-testid="stFormSubmitButton"] button {
    background: linear-gradient(90deg, #ff6b6b, #ff9f1c);
    border: none;
    font-weight: bold;
}
[data-testid="stFormSubmitButton"] button p { color: white; }
[data-testid="stMetric"] {
    background: linear-gradient(90deg, #2ec4b6, #7b2cbf);
    padding: 18px;
    border-radius: 16px;
    text-align: center;
}
[data-testid="stMetric"] * { color: white !important; }
</style>
""", unsafe_allow_html=True)

# ---------- load model and data ----------
@st.cache_resource
def load_model():
    return joblib.load("models/best_model.pkl")

@st.cache_data
def load_data():
    return clean_data(pd.read_csv("dataset/scrap price.csv")).drop(columns="price")

model, X = load_model(), load_data()

st.title("Car Price Predictor")
st.markdown("<p style='text-align:center'>Enter the car details to estimate its price.</p>",
            unsafe_allow_html=True)

# start every feature at a typical value
row = {c: X[c].median() if pd.api.types.is_numeric_dtype(X[c]) else X[c].mode()[0]
       for c in X.columns}

def pick(box, label, col):
    options = sorted(X[col].unique())
    row[col] = box.selectbox(label, options, index=options.index(row[col]),
                             format_func=str.title)

def slide(box, label, col):
    row[col] = box.slider(label, int(X[col].min()), int(X[col].max()),
                          int(X[col].median()))

# ---------- input form ----------
with st.form("car"):
    left, right = st.columns(2)

    left.subheader("🚘 Car")
    pick(left, "Brand", "brand")
    pick(left, "Body style", "carbody")
    pick(left, "Fuel type", "fueltypes")
    pick(left, "Drive wheels", "drivewheels")

    right.subheader("⚙️ Engine and weight")
    slide(right, "Engine size", "enginesize")
    slide(right, "Curb weight", "curbweight")
    slide(right, "Horsepower", "horsepower")

    submitted = st.form_submit_button("Predict price", type="primary",
                                      use_container_width=True)

# ---------- result ----------
if submitted:
    price = model.predict(pd.DataFrame([row]))[0]
    st.metric("💰 Estimated price", f"{price:,.0f}")
    st.info("Based on a Gradient Boosting model (test R² 0.945).")