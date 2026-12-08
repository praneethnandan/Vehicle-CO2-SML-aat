"""
Vehicle CO2 emissions estimator (Streamlit)
Authors: Navami Vinod Patil (1BF24AI116), Praneeth Nandan R (1BF24AI136)

Run locally:  streamlit run app.py
Needs results/final_model.joblib and results/meta.json (created by co2_pipeline.py).
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent / "results"
FUEL_LABELS = {"X": "Regular petrol", "Z": "Premium petrol", "D": "Diesel",
               "E": "Ethanol (E85)", "N": "Natural gas"}
TRANS_LABELS = {"A": "Automatic", "AM": "Automated manual", "AS": "Automatic with select shift",
                "AV": "Continuously variable (CVT)", "M": "Manual"}


@st.cache_resource
def load():
    return joblib.load(BASE / "final_model.joblib"), json.load(open(BASE / "meta.json"))


st.set_page_config(page_title="Vehicle CO2 Estimator", page_icon="🚗")
model, meta = load()

st.title("Vehicle CO₂ Emissions Estimator")
st.caption("Statistical Modeling AAT · Navami Vinod Patil (1BF24AI116) & Praneeth Nandan R (1BF24AI136) · SDG 13: Climate Action")
st.write("Estimate tailpipe CO₂ (g/km) from engine specifications alone.")

c1, c2 = st.columns(2)
engine = c1.slider("Engine size (L)", float(meta["engine_min"]), float(meta["engine_max"]), 2.0, 0.1)
cyl = c1.selectbox("Cylinders", meta["cyl_values"], index=min(2, len(meta["cyl_values"]) - 1))
fuel = c2.selectbox("Fuel type", meta["fuel_types"], format_func=lambda k: f"{k} – {FUEL_LABELS.get(k, k)}")
trans = c2.selectbox("Transmission", meta["trans_groups"], format_func=lambda k: f"{k} – {TRANS_LABELS.get(k, k)}")
vclass = st.selectbox("Vehicle class", meta["vehicle_classes"])

row = pd.DataFrame([{"engine_size": engine, "cylinders": cyl, "fuel_type": fuel,
                     "trans_group": trans, "vehicle_class": vclass}])
pred = float(model.predict(row)[0])
rmse = meta["test_rmse"]

st.metric("Predicted CO₂ emissions", f"{pred:,.0f} g/km")
st.write(f"Typical error on unseen vehicle models: about ±{rmse:.0f} g/km (test RMSE). "
         f"Likely range: {max(pred - 2 * rmse, 0):,.0f} to {pred + 2 * rmse:,.0f} g/km.")
st.caption(f"Model: {meta['model']} · test R² = {meta['test_r2']:.3f}. "
           "Based on Canadian fuel-consumption ratings; not valid for electric vehicles.")
