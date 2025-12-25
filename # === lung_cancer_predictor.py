# === lung_cancer_predictor.py ===
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import os

# --- 1) Load dataset ---
CSV_PATH = "/Users/davuluriraghuvamsy/Desktop/codes/collection framework/survey_lung_cancer.csv"   # change if needed
df = pd.read_csv(CSV_PATH)

# --- 2) Clean column names (remove leading/trailing spaces) ---
df.columns = [c.strip() for c in df.columns]

# --- 3) Target and feature handling ---
# Make a copy to avoid surprises
data = df.copy()

# Normalize target to 0/1
# Accepts 'YES'/'NO', 1/0 etc.
def normalize_target(x):
    if pd.isna(x):
        return x
    s = str(x).strip().upper()
    if s in ("YES", "1", "TRUE", "Y"):
        return 1
    return 0

if data['LUNG_CANCER'].dtype == object or data['LUNG_CANCER'].dtype.name == 'category':
    data['LUNG_CANCER'] = data['LUNG_CANCER'].apply(normalize_target)
else:
    # If already numeric but maybe 1/2 or 1/0
    data['LUNG_CANCER'] = data['LUNG_CANCER'].apply(lambda v: 1 if v==1 else 0)

# Ensure gender is consistent
data['GENDER'] = data['GENDER'].astype(str).str.strip().str.title()  # e.g. 'Male'/'Female'

# List of features we will use (order matters for CLI)
FEATURES = [
    "GENDER", "AGE", "SMOKING", "YELLOW_FINGERS", "ANXIETY", "PEER_PRESSURE",
    "CHRONIC DISEASE", "FATIGUE", "ALLERGY", "WHEEZING", "ALCOHOL CONSUMING",
    "COUGHING", "SHORTNESS OF BREATH", "SWALLOWING DIFFICULTY", "CHEST PAIN"
]

# If these exact names differ slightly, adapt FEATURES accordingly:
missing = [f for f in FEATURES if f not in data.columns]
if missing:
    raise ValueError(f"Dataset is missing columns: {missing} (rename columns or update FEATURES list).")

X = data[FEATURES].copy()
y = data['LUNG_CANCER'].copy().astype(int)

# Convert known binary numeric columns to numeric (strip spaces)
# Many columns might be 0/1 already but sometimes spaces exist; ensure integers
for c in X.columns:
    if X[c].dtype == object:
        X[c] = X[c].astype(str).str.strip()
    # Attempt to convert to numeric, otherwise leave (e.g., GENDER)
    try:
        X[c] = pd.to_numeric(X[c])
    except Exception:
        pass

# --- 4) Preprocessing pipeline ---
# Numeric columns to scale
numeric_features = ["AGE"]
# Categorical features to encode (GENDER)
categorical_features = ["GENDER"]
# The rest are already binary numeric; ensure dtype int
binary_features = [c for c in FEATURES if c not in numeric_features + categorical_features]

# ColumnTransformer: scale AGE, encode GENDER, pass through binary features
preprocessor = ColumnTransformer(transformers=[
    ("num", StandardScaler(), numeric_features),
    ("cat", OrdinalEncoder(categories=[["Female", "Male"]], handle_unknown='use_encoded_value', unknown_value=-1), categorical_features),
], remainder="passthrough")  # passthrough keeps binary features in original order

# Build pipeline with RandomForest
pipeline = Pipeline([
    ("preproc", preprocessor),
    ("clf", RandomForestClassifier(n_estimators=200, random_state=42))
])

# --- 5) Train-test split & train ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
pipeline.fit(X_train, y_train)

# Evaluate quickly
y_pred = pipeline.predict(X_test)
print("Test Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Save pipeline for reuse
MODEL_PATH = "lung_cancer_rf_pipeline.joblib"
joblib.dump(pipeline, MODEL_PATH)
print("Saved model to:", MODEL_PATH)

# --- 6) Prediction helper function ---
def predict_patient(input_dict, model=None):
    """
    input_dict: dict with keys equal to FEATURES list names.
      Example:
      {
        "GENDER": "Male",
        "AGE": 55,
        "SMOKING": 1,
        "YELLOW_FINGERS": 1,
        ...
      }
    returns: dict { 'prediction': 'YES'/'NO', 'probability': float, 'raw': int }
    """
    if model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError("Trained model not found. Run training first.")
        model = joblib.load(MODEL_PATH)

    # Build single-row dataframe preserving feature order
    row = {k: input_dict.get(k, None) for k in FEATURES}
    row_df = pd.DataFrame([row], columns=FEATURES)

    # Clean same way as training
    row_df['GENDER'] = row_df['GENDER'].astype(str).str.strip().str.title()
    for c in binary_features:
        if row_df[c].dtype == object:
            try:
                row_df[c] = pd.to_numeric(row_df[c])
            except:
                row_df[c] = row_df[c].apply(lambda v: 1 if str(v).strip().lower() in ("1","yes","y","true") else 0)
    # Age numeric
    row_df['AGE'] = pd.to_numeric(row_df['AGE'])

    # Predict
    raw_pred = int(model.predict(row_df)[0])
    proba = float(model.predict_proba(row_df)[0][1]) if hasattr(model, "predict_proba") else None
    return {
        "prediction": "YES" if raw_pred==1 else "NO",
        "raw": raw_pred,
        "probability": proba
    }

# --- 7) Example interactive CLI (optional) ---
def cli_prompt_and_predict():
    print("Enter patient details. For yes/no questions, type 1 for Yes, 0 for No.")
    user_input = {}
    # GENDER
    g = input("GENDER (Male/Female): ").strip().title()
    user_input["GENDER"] = g if g in ("Male", "Female") else "Male"
    # AGE
    user_input["AGE"] = int(input("AGE (years): ").strip())
    # Binary features
    for col in binary_features:
        val = input(f"{col} (1=Yes / 0=No): ").strip()
        user_input[col] = int(val) if val in ("0","1") else 0
    result = predict_patient(user_input)
    print("\n--- Prediction Result ---")
    print("Lung Cancer Prediction:", result['prediction'])
    if result['probability'] is not None:
        print("Probability (of positive): {:.2%}".format(result['probability']))
    print("-------------------------")
    return result

# If running this file directly, call the CLI
if __name__ == "__main__":
    cli_prompt_and_predict()

# === end of script ===