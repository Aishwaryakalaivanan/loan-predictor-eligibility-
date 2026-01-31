import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer

# Load Dataset
df = pd.read_csv("C:\Users\admin\Desktop\loan\Employee\Data\loan_approval_dataset.csv")
df.columns = df.columns.str.strip()

# Show sample
st.write("### Sample Data")
st.dataframe(df.head())

# Target column
target_column = "loan_status"
feature_columns = ["income_annum", "loan_amount", "cibil_score", "self_employed"]

if target_column not in df.columns:
    st.error(f"'{target_column}' column not found in dataset.")
    st.stop()

# Show unique values for debugging
st.write("### Unique values in loan_status:")
st.write(df[target_column].unique())

# Handle target column automatically
df[target_column] = df[target_column].astype(str).str.strip()

mapping_dicts = [
    {"Approved": 1, "Rejected": 0},   # case 1
    {"Y": 1, "N": 0},                 # case 2
    {"1": 1, "0": 0}                  # case 3
]

mapped = False
for mapping in mapping_dicts:
    if set(df[target_column].unique()).issubset(set(mapping.keys())):
        df[target_column] = df[target_column].map(mapping)
        mapped = True
        break

if not mapped:
    st.error("❌ Could not map loan_status values automatically. Please check dataset.")
    st.stop()

# Handle categorical feature self_employed
if "self_employed" in df.columns:
    df["self_employed"] = df["self_employed"].map({"Yes": 1, "No": 0})

# Handle education if present
if "education" in df.columns:
    df["education"] = df["education"].map({"Graduate": 1, "Not Graduate": 0})

# Convert cibil_score
df["cibil_score"] = pd.to_numeric(df["cibil_score"], errors="coerce").fillna(0)

# Filter valid rows
mask = df[target_column].notna()
X = df.loc[mask, feature_columns]
y = df.loc[mask, target_column]

if X.empty:
    st.error("❌ No data available after filtering target values.")
    st.stop()

# Impute missing values
imputer = SimpleImputer(strategy="mean")
X_imputed = imputer.fit_transform(X)

# Train model
model = LogisticRegression(max_iter=1000)
model.fit(X_imputed, y)

# --- Streamlit UI ---
st.title("📊 Loan Eligibility Predictor")

income = st.number_input("Annual Income (₹)", min_value=0)
loan_amount = st.number_input("Loan Amount (₹)", min_value=0)
cibil_score = st.number_input("CIBIL Score", min_value=0, max_value=900)
self_employed_input = st.selectbox("Are you self-employed?", ("No", "Yes"))
self_employed = 1 if self_employed_input == "Yes" else 0

if st.button("🔍 Check Eligibility"):
    input_data = np.array([[income, loan_amount, cibil_score, self_employed]])
    input_imputed = imputer.transform(input_data)
    prediction = model.predict(input_imputed)
    probability = model.predict_proba(input_imputed)[0][1] * 100

    if prediction[0] == 1:
        st.success(f"✅ Loan Approved! (Chance: {probability:.2f}%)")
    else:
        st.error(f"❌ Loan Rejected. (Chance: {probability:.2f}%)")
