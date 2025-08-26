# evaluate_model.py

import os
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score
import xgboost as xgb # Required for XGBoost model handling

# ------------------------
# Paths Configuration
# ------------------------
# Get the absolute path to the project root directory,
# assuming this script (evaluate_model.py) is in 'scripts/'
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

DATA_PATH = os.path.join(PROJECT_ROOT, "data", "budget_training_data.csv")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
ENCODER_DIR = os.path.join(PROJECT_ROOT, "encoders")
ENCODER_PATH = os.path.join(ENCODER_DIR, "industry_encoder.pkl")

# ------------------------
# Define Target Columns and Feature Order
# These must match your train_model.py and ml_utils.py precisely
# ------------------------
TARGET_COLUMNS = [
    "SIEM_Budget", "EDR_Budget", "NDR_Budget",
    "Firewall_Budget", "DLP_Budget",
    "IAM_Budget", "Cloud_Security_Budget",
    "Training_Budget", "IR_Budget", "Vuln_Management_Budget"
]

# This order MUST precisely match the features used during training
# after 'Org_ID' and target columns were dropped and 'Industry_Sector' was encoded.
FEATURE_COLUMNS_ORDER = [
    "Industry_Sector", # Encoded numerical value for industry
    "Total_Budget",
    "Compliance_Score",
    "MTTD",
    "MTTR",
    "Phishing_Incidents",
    "Malware_Detections",
    "DLP_Violations",
    "SIEM_Alerts",
    "EDR_Threats_Blocked",
    "Skill_Gap_Index",
    "Tool_Utilization_Score",
    "Process_Maturity_Level",
    "Ransomware_Exposure",
    "Patch_Compliance_Rate",
    "Cloud_Misconfigurations",
    "Zero_Trust_Adoption_Level",
    "Data_Classification_Coverage",
    "Avg_Budget_Last5Y",
    "Avg_ROI_Last5Y"
]

# ------------------------
# 1. Load Data
# ------------------------
print(f"Loading dataset from: {DATA_PATH}")
try:
    df = pd.read_csv(DATA_PATH)
    print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns.")
except FileNotFoundError:
    print(f"Error: Dataset not found at {DATA_PATH}. Please run generate_sample_data.py first.")
    exit()
except Exception as e:
    print(f"Error loading dataset: {e}")
    exit()

# ------------------------
# 2. Load Encoder and Preprocess Data
# ------------------------
print(f"Loading Industry_Sector encoder from: {ENCODER_PATH}")
try:
    industry_encoder = joblib.load(ENCODER_PATH)
    print("Industry_Sector encoder loaded successfully.")
except FileNotFoundError:
    print(f"Error: Industry_Sector encoder not found at {ENCODER_PATH}. Please run train_model.py first.")
    exit()
except Exception as e:
    print(f"Error loading encoder: {e}")
    exit()

# Encode Industry_Sector in the DataFrame
df["Industry_Sector"] = industry_encoder.transform(df["Industry_Sector"])

# Prepare features (X) and actual targets (y)
X = df[FEATURE_COLUMNS_ORDER] # Select and order features based on defined list
y_dict = {target: df[target] for target in TARGET_COLUMNS}
print(f"Features (X) shape: {X.shape}")
print(f"Target variables (Y) loaded for {len(y_dict)} categories.")

# ------------------------
# 3. Load Models and Evaluate
# ------------------------
evaluation_results = {}
print("\n--- Starting Model Evaluation ---")

for target in TARGET_COLUMNS:
    model_filename = f"{target}_model.pkl"
    model_path = os.path.join(MODEL_DIR, model_filename)
    print(f"\nEvaluating model for {target}...")
    print(f"Attempting to load model from: {model_path}")

    try:
        model = joblib.load(model_path)
        print(f"Successfully loaded model for {target}.")

        # Make predictions
        y_pred = model.predict(X)

        # Calculate metrics
        mae = mean_absolute_error(y_dict[target], y_pred)
        r2 = r2_score(y_dict[target], y_pred)

        evaluation_results[target] = {"MAE": mae, "R2": r2}

        print(f"  Mean Absolute Error (MAE): ${mae:,.2f}")
        print(f"  R-squared (R2) Score: {r2:.4f}")

    except FileNotFoundError:
        print(f"Error: Model file not found for {target} at {model_path}. Please ensure train_model.py was run successfully.")
        evaluation_results[target] = {"MAE": "N/A", "R2": "N/A - Model Not Found"}
    except Exception as e:
        print(f"Error evaluating model for {target}: {e}")
        evaluation_results[target] = {"MAE": "Error", "R2": "Error - " + str(e)}

print("\n--- Evaluation Complete ---")
print("\n--- Summary of Model Performance ---")
for target, metrics in evaluation_results.items():
    mae_str = f"${metrics['MAE']:,.2f}" if isinstance(metrics['MAE'], float) else metrics['MAE']
    r2_str = f"{metrics['R2']:.4f}" if isinstance(metrics['R2'], float) else metrics['R2']
    print(f"- {target}: MAE = {mae_str}, R-squared = {r2_str}")

print("\nSuggestions for interpreting results:")
st.markdown("1.  **Mean Absolute Error (MAE):** This tells you, on average, how much your predictions deviate from the actual values. For instance, an MAE of `$50,000` means your model's predictions are typically off by `$50,000`. A lower MAE is better. ")
st.markdown("2.  **R-squared (R2):** This indicates how well your model explains the variance in the target variable. An R2 of `0.80` means 80% of the variability in budget allocations can be explained by your model's inputs. A value closer to `1.0` is better. ")
st.markdown("Keep in mind that evaluation on the **training data** (as done here) can sometimes show inflated performance. For a more robust assessment, a **separate test set** is typically used.")
