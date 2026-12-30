import pandas as pd
import streamlit as st
from preprocessing import clean_data

st.set_page_config(page_title="Car Price Predictor", page_icon="🚗", layout="wide")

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
@st.cache_data
def load_data():
    raw = pd.read_csv("dataset/scrap price.csv")
    return raw, clean_data(raw)

raw, data = load_data()
X = data.drop(columns="price")

st.title("Car Price Finder")
st.write("Pick a car from the dataset to fill in every detail, or type the values. Prices are shown only for cars in the dataset.")

i = st.selectbox("Car", range(len(raw)),
                 format_func=lambda n: f"{raw.ID[n]}. {raw['name'][n].title()}")

groups = {
    "🚘 Car": ["brand", "symboling", "carbody", "doornumbers", "drivewheels", "enginelocation"],
    "📏 Size and weight": ["wheelbase", "carlength", "carwidth", "carheight", "curbweight"],
    "⚙️ Engine": ["enginetype", "cylindernumber", "enginesize", "boreratio", "stroke",
                  "compressionratio", "horsepower", "peakrpm"],
    "⛽ Fuel and mileage": ["fueltypes", "fuelsystem", "aspiration", "citympg", "highwaympg"],
}
labels = {"brand": "Brand", "symboling": "Insurance risk rating", "carbody": "Body style",
          "doornumbers": "Doors", "drivewheels": "Drive wheels", "enginelocation": "Engine position",
          "wheelbase": "Wheelbase", "carlength": "Length", "carwidth": "Width",
          "carheight": "Height", "curbweight": "Curb weight", "enginetype": "Engine type",
          "cylindernumber": "Cylinders", "enginesize": "Engine size", "boreratio": "Bore ratio",
          "stroke": "Stroke", "compressionratio": "Compression ratio", "horsepower": "Horsepower",
          "peakrpm": "Peak RPM", "fueltypes": "Fuel type", "fuelsystem": "Fuel system",
          "aspiration": "Aspiration", "citympg": "City mpg", "highwaympg": "Highway mpg"}
whole = {"symboling", "doornumbers", "cylindernumber"}

# ---------- input form ----------
row = {}
with st.form("car"):
    for title, cols in groups.items():
        st.subheader(title)
        boxes = st.columns(3)
        for n, col in enumerate(cols):
            box, value, key = boxes[n % 3], X[col].iloc[i], f"{col}_{i}"
            if col in whole or not pd.api.types.is_numeric_dtype(X[col]):
                options = sorted(X[col].unique().tolist())
                row[col] = box.selectbox(labels[col], options, key=key,
                                         index=options.index(value))
            else:
                kind = int if pd.api.types.is_integer_dtype(X[col]) else float
                row[col] = box.number_input(labels[col], value=kind(value), key=key)
    submitted = st.form_submit_button("Show price", type="primary",
                                      use_container_width=True)

# ---------- result ----------
if submitted:
    same = pd.DataFrame({c: X[c] == row[c] for c in X.columns})
    matches = same.all(axis=1)
    if matches.any():
        # several cars can share all details, so prefer the one picked above
        found = [i] if matches.iloc[i] else matches[matches].index
        prices = " or ".join(f"{p:,.0f}" for p in sorted(data.price.iloc[found].unique()))
        st.metric("Predicted Price ", prices)
    else:
        wrong = [labels[c] for c in X.columns if not same[c].iloc[i]]
        st.error("Enter correct value. These do not match the selected car: "
                 + ", ".join(wrong))
