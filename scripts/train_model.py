import os
import pandas as pd
import joblib
import pickle
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBRegressor

# ------------------------
# Paths
# ------------------------
# Get the absolute path to the project root directory, assuming this script is in 'scripts/'
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

DATA_PATH = os.path.join(PROJECT_ROOT, "data", "budget_training_data.csv")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
ENCODER_DIR = os.path.join(PROJECT_ROOT, "encoders")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(ENCODER_DIR, exist_ok=True)

# ------------------------
# Load dataset
# ------------------------
df = pd.read_csv(DATA_PATH)
print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns from {DATA_PATH}")

# ------------------------
# Encode Industry_Sector
# ------------------------
industry_encoder = LabelEncoder()
df["Industry_Sector"] = industry_encoder.fit_transform(df["Industry_Sector"])

# Save encoder
encoder_path = os.path.join(ENCODER_DIR, "industry_encoder.pkl")
with open(encoder_path, "wb") as f:
    pickle.dump(industry_encoder, f)
print(f"Industry_Sector encoder saved at {encoder_path}")

# ------------------------
# Define target columns
# ------------------------
target_columns = [
    "SIEM_Budget", "EDR_Budget", "NDR_Budget",
    "Firewall_Budget", "DLP_Budget",
    "IAM_Budget", "Cloud_Security_Budget",
    "Training_Budget", "IR_Budget", "Vuln_Management_Budget"
]

# ------------------------
# Prepare features (X)
# ------------------------
X = df.drop(columns=target_columns + ["Org_ID"])
print(f"Features for training: {list(X.columns)}")

# Prepare target dict
y_dict = {target: df[target] for target in target_columns}

# ------------------------
# Train and save models
# ------------------------
for target in target_columns:
    print(f"Training model for {target}...")
    model = XGBRegressor(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=6,
        random_state=42,
        verbosity=0 # Suppress XGBoost verbose output during training
    )
    model.fit(X, y_dict[target])
    
    # Save models with the specified naming convention: {target}_model.pkl
    model_path = os.path.join(MODEL_DIR, f"{target}_model.pkl")
    joblib.dump(model, model_path)
    print(f"Model saved at {model_path}")

print("✅ All models and encoder saved successfully!")

