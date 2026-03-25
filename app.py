import os
import io
import joblib
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from azure.storage.filedatalake import DataLakeServiceClient

load_dotenv()

st.set_page_config(page_title="MRB AI Cost Estimator", page_icon="🏗️", layout="wide")

# Azure configs
ACCOUNT_NAME = os.getenv("AZURE_STORAGE_ACCOUNT")
ACCOUNT_KEY = os.getenv("AZURE_STORAGE_KEY")
FILE_SYSTEM = os.getenv("AZURE_FILE_SYSTEM", "curated")
MODEL_PATH = os.getenv("AZURE_MODEL_PATH", "models/mrb_model_bundle.joblib")

# Load model from Azure Data Lake
@st.cache_resource
def load_model():
    try:
        if not ACCOUNT_NAME or not ACCOUNT_KEY:
            return None
        
        account_url = f"https://{ACCOUNT_NAME}.dfs.core.windows.net"
        service_client = DataLakeServiceClient(account_url=account_url, credential=ACCOUNT_KEY)
        file_system_client = service_client.get_file_system_client(FILE_SYSTEM)
        file_client = file_system_client.get_file_client(MODEL_PATH)

        model_bytes = file_client.download_file().readall()
        return joblib.load(io.BytesIO(model_bytes))

    except Exception as e:
        return None

bundle = load_model()

# Show demo mode indicator
if not bundle:
    st.info("📊 Running in DEMO MODE - Using rule-based estimations")

# ---------- Fallback Logic ----------
def rule_based_cost(sq_ft, roof_type, state, client_type):
    base = {"TPO":6.5,"Metal":9.2,"ModBit":7.1,"BUR":7.8,"EPDM":6.9}
    state_mult = {"TX":1.0,"CA":1.3,"FL":1.1,"CO":1.15,"AZ":1.05}
    return sq_ft * base[roof_type] * state_mult[state]

def predict_cost(sq_ft, roof_type, state, client_type):
    if bundle and "cost_model" in bundle:
        row = pd.DataFrame([{
            "sq_ft": sq_ft,
            "roof_type": roof_type,
            "state": state,
            "client_type": client_type
        }])
        return float(bundle["cost_model"].predict(row)[0])
    return rule_based_cost(sq_ft, roof_type, state, client_type)

def predict_win(bid, cost, sq_ft, roof_type, state, client_type):
    margin = (bid - cost) / cost

    if bundle and "bid_model" in bundle:
        row = pd.DataFrame([{
            "bid_price": bid,
            "estimated_cost": cost,
            "sq_ft": sq_ft,
            "margin_pct": margin,
            "roof_type": roof_type,
            "state": state,
            "client_type": client_type
        }])
        return float(bundle["bid_model"].predict_proba(row)[0][1])

    # fallback
    if margin > 0.22: return 0.85
    if margin > 0.15: return 0.65
    return 0.4

# ---------- UI ----------
st.title("MRB Contractors - AI Cost Estimator")

col1, col2 = st.columns(2)

with col1:
    roof = st.selectbox("Roof Type", ["TPO","Metal","ModBit","BUR","EPDM"])
    sqft = st.number_input("Square Footage", 1000, 100000, 42000)

with col2:
    state = st.selectbox("State", ["TX","CA","FL","CO","AZ"])
    client = st.selectbox("Client Type", ["office","hotel","hospital","warehouse","government"])

if st.button("Get Estimate"):

    cost = predict_cost(sqft, roof, state, client)

    st.subheader("Estimated Cost")
    st.success(f"${cost:,.0f}")

    st.subheader("Bid Recommendations")

    bids = [
        ("Conservative", cost*1.22),
        ("Target", cost*1.15),
        ("Aggressive", cost*1.08)
    ]

    for name, b in bids:
        prob = predict_win(b, cost, sqft, roof, state, client)
        st.write(f"**{name}** - ${b:,.0f}")
        st.progress(prob, text=f"{prob:.0%}")
