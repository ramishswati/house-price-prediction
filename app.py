import streamlit as st
import pandas as pd
import numpy as np
import pickle

# Model load karo
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('columns.pkl', 'rb') as f:
    feature_columns = pickle.load(f)

st.set_page_config(page_title="House Price Predictor", page_icon="🏠")

st.title("🏠 House Price Prediction")
st.markdown("Apne ghar ki details bharein aur price jaanein!")

st.sidebar.header("📋 Ghar ki Details")

# Important features
overall_qual = st.sidebar.slider("Overall Quality (1-10)", 1, 10, 5)
gr_liv_area = st.sidebar.number_input("Living Area (sq ft)", 500, 6000, 1500)
garage_cars = st.sidebar.slider("Garage Cars", 0, 4, 2)
total_bsmt_sf = st.sidebar.number_input("Basement Area (sq ft)", 0, 3000, 800)
year_built = st.sidebar.number_input("Year Built", 1900, 2024, 2000)
bedroom = st.sidebar.slider("Bedrooms", 1, 8, 3)
bathroom = st.sidebar.slider("Bathrooms", 1, 4, 2)
lot_area = st.sidebar.number_input("Lot Area (sq ft)", 1000, 50000, 8000)

if st.sidebar.button("🔍 Price Predict Karo!"):
    # Input data banao
    input_data = pd.DataFrame(
        np.zeros((1, len(feature_columns))),
        columns=feature_columns
    )
    
    # Values set karo
    if 'OverallQual' in feature_columns:
        input_data['OverallQual'] = overall_qual
    if 'GrLivArea' in feature_columns:
        input_data['GrLivArea'] = gr_liv_area
    if 'GarageCars' in feature_columns:
        input_data['GarageCars'] = garage_cars
    if 'TotalBsmtSF' in feature_columns:
        input_data['TotalBsmtSF'] = total_bsmt_sf
    if 'YearBuilt' in feature_columns:
        input_data['YearBuilt'] = year_built
    if 'BedroomAbvGr' in feature_columns:
        input_data['BedroomAbvGr'] = bedroom
    if 'FullBath' in feature_columns:
        input_data['FullBath'] = bathroom
    if 'LotArea' in feature_columns:
        input_data['LotArea'] = lot_area
    
    # Prediction
    prediction = model.predict(input_data)[0]
    
    st.success(f"### 💰 Estimated Price: ${prediction:,.0f}")
    
    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Min Range", f"${prediction*0.9:,.0f}")
    with col2:
        st.metric("Max Range", f"${prediction*1.1:,.0f}")

else:
    st.info("👈 Left side mein details bharo aur predict button dabao!")

st.markdown("---")
st.caption("Made by Ramish Khan | AI Engineer")