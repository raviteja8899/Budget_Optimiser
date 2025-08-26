# ml_utils.py

import joblib
import os
import pandas as pd
from typing import Dict, List, Any
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
from datetime import datetime

# Define the expected order of features for the models.
# This order MUST precisely match the column order of the 'X' DataFrame
# used during training in train_model.py after dropping 'Org_ID' and target columns.
# Based on generate_sample_data.py's column creation and train_model.py's drop logic,
# Industry_Sector will be the first feature.
TRAINING_FEATURES_ORDER = [
    "Industry_Sector", # Moved to the beginning to match training data's actual order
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

# Define the names of the models (and thus the prediction outputs)
MODEL_NAMES = [
    "SIEM_Budget", "EDR_Budget", "NDR_Budget", "Firewall_Budget", "DLP_Budget",
    "IAM_Budget", "Cloud_Security_Budget", "Training_Budget",
    "IR_Budget", "Vuln_Management_Budget"
]

def load_models_and_encoder(
    models_dir: str, # Expects absolute or relative path from caller (e.g., from main.py)
    encoders_dir: str # Expects absolute or relative path from caller
) -> Dict[str, Any]:
    """
    Loads all XGBoost regression models (from .pkl files) and the Industry_Sector LabelEncoder.
    Converts paths to absolute paths before loading to ensure robustness.
    """
    loaded_assets = {}

    # Resolve encoder path to its absolute form
    encoder_path = os.path.abspath(os.path.join(encoders_dir, "industry_encoder.pkl"))
    try:
        loaded_assets['industry_encoder'] = joblib.load(encoder_path)
        print(f"Successfully loaded Industry_Sector encoder from {encoder_path}")
    except FileNotFoundError:
        print(f"Error: Industry_Sector encoder not found at {encoder_path}")
        raise
    except Exception as e:
        print(f"Error loading Industry_Sector encoder from {encoder_path}: {e}")
        raise

    for model_name_base in MODEL_NAMES:
        model_filename = f"{model_name_base}_model.pkl"
        # Resolve model path to its absolute form
        model_path = os.path.abspath(os.path.join(models_dir, model_filename))
        try:
            loaded_assets[model_name_base] = joblib.load(model_path)
            print(f"Successfully loaded {model_name_base} from {model_path}")
        except FileNotFoundError:
            print(f"Error: Model file not found for {model_name_base} at {model_path}")
            raise
        except Exception as e:
            print(f"Error loading model {model_name_base} from {model_path}: {e}")
            raise

    return loaded_assets

def load_historical_data_and_sources(data_dir: str) -> Dict[str, Any]:
    """
    Loads historical budget data, ROI data, and credible sources.
    Converts paths to absolute paths before loading to ensure robustness.
    """
    loaded_data = {}
    
    # Resolve budget history path to its absolute form
    budget_history_path = os.path.abspath(os.path.join(data_dir, "budget_history.csv"))
    try:
        loaded_data['budget_history'] = pd.read_csv(budget_history_path)
        print(f"Loaded budget history from {budget_history_path}")
    except FileNotFoundError:
        print(f"Error: budget_history.csv not found at {budget_history_path}")
        raise
    except Exception as e:
        print(f"Error loading budget_history.csv: {e}")
        raise

    # Resolve ROI history path to its absolute form
    budget_roi_path = os.path.abspath(os.path.join(data_dir, "budget_roi.csv"))
    try:
        loaded_data['budget_roi'] = pd.read_csv(budget_roi_path)
        print(f"Loaded budget ROI from {budget_roi_path}")
    except FileNotFoundError:
        print(f"Error: budget_roi.csv not found at {budget_roi_path}")
        raise
    except Exception as e:
        print(f"Error loading budget_roi.csv: {e}")
        raise

    # Resolve credible sources path to its absolute form
    credible_sources_path = os.path.abspath(os.path.join(data_dir, "credible_sources.json"))
    try:
        with open(credible_sources_path, 'r') as f:
            import json
            loaded_data['credible_sources'] = json.load(f)
        print(f"Loaded credible sources from {credible_sources_path}")
    except FileNotFoundError:
        print(f"Error: credible_sources.json not found at {credible_sources_path}")
        raise
    except Exception as e:
        print(f"Error loading credible_sources.json: {e}")
        raise

    return loaded_data

def preprocess_input(
    data: Dict[str, Any],
    industry_encoder: LabelEncoder,
    training_features_order: List[str]
) -> pd.DataFrame:
    """
    Preprocesses the input data for prediction.
    Org_ID is removed as it's not a feature for the ML model.
    """
    # Create a dictionary with default values (0) for all expected features
    processed_data = {feature: 0 for feature in training_features_order}
    
    # Iterate over input data, skipping 'Org_ID' which is not an ML feature
    for key, value in data.items():
        if key == "Org_ID": # Skip Org_ID for ML features
            continue
        if key in processed_data:
            processed_data[key] = value

    processed_df = pd.DataFrame([processed_data])

    # Encode 'Industry_Sector'
    if 'Industry_Sector' in processed_df.columns:
        try:
            unknown_sectors = [s for s in processed_df['Industry_Sector'] if s not in industry_encoder.classes_]
            if unknown_sectors:
                # Log or handle unknown sectors
                raise ValueError(f"Unknown Industry_Sector(s) encountered: {unknown_sectors}. "
                                 "Ensure they are among the categories the model was trained on: "
                                 f"{list(industry_encoder.classes_)}")
            processed_df['Industry_Sector'] = industry_encoder.transform(
                processed_df['Industry_Sector']
            )
        except ValueError as e:
            raise ValueError(f"Error encoding Industry_Sector: {e}")
        except Exception as e:
            print(f"Unexpected error during Industry_Sector encoding: {e}")
            raise

    # Reorder columns to match the training features order
    # This is the critical step to ensure feature order matches training
    final_df = processed_df[training_features_order]

    return final_df

def get_org_historical_budgets(org_id: str, budget_history_df: pd.DataFrame, num_years: int = 5) -> Dict[str, List[Dict[str, Any]]]:
    """
    Retrieves historical budget data for a given organization and number of years.
    """
    current_year = datetime.now().year
    relevant_years = range(current_year - num_years, current_year)

    org_budgets = budget_history_df[
        (budget_history_df['Org_ID'] == org_id) &
        (budget_history_df['Year'].isin(relevant_years))
    ]

    historical_budgets_output = {category: [] for category in MODEL_NAMES}
    for category in MODEL_NAMES:
        category_data = org_budgets[org_budgets['Budget_Category'] == category]
        for _, row in category_data.sort_values(by='Year').iterrows():
            historical_budgets_output[category].append({
                "year": int(row['Year']),
                "amount": float(row['Budget_Amount'])
            })
    return historical_budgets_output

def get_org_historical_roi(org_id: str, budget_roi_df: pd.DataFrame, num_years: int = 5) -> List[Dict[str, Any]]:
    """
    Retrieves historical ROI data for a given organization and number of years.
    """
    current_year = datetime.now().year
    relevant_years = range(current_year - num_years, current_year)

    org_roi = budget_roi_df[
        (budget_roi_df['Org_ID'] == org_id) &
        (budget_roi_df['Year'].isin(relevant_years))
    ]

    roi_output = []
    for _, row in org_roi.sort_values(by='Year').iterrows():
        roi_output.append({
            "year": int(row['Year']),
            "roi": float(row['ROI'])
        })
    return roi_output

def calculate_budget_changes(
    current_predictions: Dict[str, float],
    historical_budgets: Dict[str, List[Dict[str, Any]]]
) -> Dict[str, str]:
    """
    Compares current predictions with the last available historical budget
    for each category and generates a simple explanation.
    """
    explanations = {}
    for category, pred_amount in current_predictions.items():
        if category in historical_budgets and historical_budgets[category]:
            # Get the last recorded historical budget for this category
            last_year_data = historical_budgets[category][-1]
            last_year_amount = last_year_data['amount']
            last_year = last_year_data['year']

            if last_year_amount > 0:
                change_percent = ((pred_amount - last_year_amount) / last_year_amount) * 100
                change_type = "increase" if change_percent >= 0 else "decrease"
                
                # *** MOST ROBUST FORMATTING ATTEMPT ***
                # Using a list of parts and then joining them with a literal separator
                explanation_parts = [
                    f"Predicted {category} of ${pred_amount:,.2f}.",
                    f"This represents a {abs(change_percent):,.2f}% {change_type}.",
                    f"Compared to last year's actual budget of ${last_year_amount:,.2f} (from {last_year})."
                ]
                explanation = " | ".join(explanation_parts) # Join with " | " to force separation
            else:
                # Handle case where last_year_amount is zero to avoid division by zero
                explanation = (
                    f"Predicted {category} of ${pred_amount:,.2f}. "
                    f"Last year's budget ({last_year}) was $0.00."
                )
        else:
            explanation = f"Predicted {category} of ${pred_amount:,.2f}. No historical data found for comparison."
        explanations[category] = explanation
    return explanations

def analyze_overall_roi_trend(historical_roi: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Analyzes the overall ROI trend and provides a summary.
    """
    if not historical_roi:
        return {
            "start_year": None,
            "end_year": None,
            "avg_roi_period": None,
            "trend_summary": "No historical ROI data available."
        }

    df_roi = pd.DataFrame(historical_roi).sort_values(by='year')
    start_year = df_roi['year'].min()
    end_year = df_roi['year'].max()
    avg_roi_period = df_roi['roi'].mean()

    if len(df_roi) > 1:
        initial_roi = df_roi.iloc[0]['roi']
        final_roi = df_roi.iloc[-1]['roi']

        if final_roi > initial_roi * 1.05: # 5% increase threshold
            trend_summary = "The organization has shown an **increasing trend** in ROI over the past years, suggesting improved efficiency or return on security investments."
        elif final_roi < initial_roi * 0.95: # 5% decrease threshold
            trend_summary = "The organization has shown a **decreasing trend** in ROI over the past years, indicating potential areas for re-evaluation of security investments."
        else:
            trend_summary = "The organization has maintained a **relatively consistent trend** in ROI over the past years, indicating stable returns on security investments."
    else:
        trend_summary = "Only one year of historical ROI data available; trend analysis is limited."

    return {
        "start_year": int(start_year),
        "end_year": int(end_year),
        "avg_roi_period": float(avg_roi_period),
        "trend_summary": trend_summary
    }

