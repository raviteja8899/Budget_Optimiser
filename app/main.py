# main.py

from fastapi import FastAPI, HTTPException, status
from pydantic import ValidationError
from typing import Dict, Any
import os
import uvicorn
import joblib
import pandas as pd
import xgboost as xgb # Required for XGBoost model handling
import json # For loading credible sources from JSON

# Import helper functions and schemas
from ml_utils import (
    load_models_and_encoder, preprocess_input, load_historical_data_and_sources,
    get_org_historical_budgets, get_org_historical_roi, calculate_budget_changes,
    analyze_overall_roi_trend, TRAINING_FEATURES_ORDER, MODEL_NAMES
)
from schema import BudgetPredictionRequest, PredictionResponse, HistoricalBudgetEntry, OverallROINetChange

app = FastAPI(
    title="Cybersecurity Budget Optimizer API",
    description="API for predicting cybersecurity budget allocations across different categories "
                "based on various organizational and security metrics, including historical context and sources.",
    version="1.0.0"
)

# Global variables to store loaded ML assets and historical data
loaded_ml_assets: Dict[str, Any] = {}
loaded_historical_data: Dict[str, Any] = {}

@app.on_event("startup")
async def startup_event():
    """
    Load ML models, encoder, historical data, and credible sources when the application starts.
    """
    print("Starting up and loading ML models, encoder, and historical data...")
    try:
        # Define base directory for main.py
        BASE_DIR = os.path.dirname(os.path.abspath(__file__))

        # Calculate paths to models, encoders, and data directories relative to BASE_DIR
        # '..' goes up one level from 'app' to 'Budget_Optimiser'
        models_dir = os.path.join(BASE_DIR, "..", "models")
        encoders_dir = os.path.join(BASE_DIR, "..", "encoders")
        data_dir = os.path.join(BASE_DIR, "..", "data")

        # --- DIAGNOSTIC PRINTS START ---
        print(f"DEBUG: Calculated models_dir: {models_dir}")
        print(f"DEBUG: Calculated encoders_dir: {encoders_dir}")
        print(f"DEBUG: Calculated data_dir: {data_dir}")

        # Check existence of key files
        test_model_path = os.path.join(models_dir, "SIEM_Budget_model.pkl")
        test_encoder_path = os.path.join(encoders_dir, "industry_encoder.pkl")
        test_data_path = os.path.join(data_dir, "budget_training_data.csv")

        print(f"DEBUG: Does SIEM_Budget_model.pkl exist? {os.path.exists(test_model_path)}")
        print(f"DEBUG: Does industry_encoder.pkl exist? {os.path.exists(test_encoder_path)}")
        print(f"DEBUG: Does budget_training_data.csv exist? {os.path.exists(test_data_path)}")
        # --- DIAGNOSTIC PRINTS END ---


        # --- Create dummy files for local testing if not present ---
        # These dummy creations are primarily for initial setup / development convenience.
        # For actual predictions, you MUST run generate_sample_data.py and train_model.py
        os.makedirs(models_dir, exist_ok=True)
        os.makedirs(encoders_dir, exist_ok=True)
        os.makedirs(data_dir, exist_ok=True)

        # Dummy encoder (from generate_sample_data.py's sectors)
        encoder_path = os.path.join(encoders_dir, "industry_encoder.pkl")
        if not os.path.exists(encoder_path):
            print(f"Creating dummy encoder at {encoder_path}")
            from sklearn.preprocessing import LabelEncoder
            dummy_encoder = LabelEncoder()
            industry_sectors = [
                "Finance", "Healthcare", "Technology", "Retail", "Manufacturing",
                "Government", "Energy", "Telecom", "Education", "Transportation"
            ]
            dummy_encoder.fit(industry_sectors)
            joblib.dump(dummy_encoder, encoder_path)

        # Dummy models
        for model_name_base in MODEL_NAMES:
            model_filename = f"{model_name_base}_model.pkl" # Matches train_model.py output
            model_path = os.path.join(models_dir, model_filename)
            if not os.path.exists(model_path):
                print(f"Creating dummy model for {model_name_base} at {model_path}")
                dummy_model = xgb.XGBRegressor(objective='reg:squarederror', n_estimators=10, random_state=42)
                dummy_X = pd.DataFrame([[0.0] * len(TRAINING_FEATURES_ORDER)], columns=TRAINING_FEATURES_ORDER)
                dummy_y = [1000.0] # Predict 1000 for dummy
                dummy_model.fit(dummy_X, dummy_y)
                joblib.dump(dummy_model, model_path)

        # Dummy historical data (minimal for startup, recommend running generate_sample_data.py)
        # These dummy data files should be replaced by actual data from generate_sample_data.py
        budget_history_path = os.path.join(data_dir, "budget_history.csv")
        if not os.path.exists(budget_history_path):
            print(f"Creating dummy budget_history.csv at {budget_history_path}")
            dummy_history_df = pd.DataFrame({
                "Org_ID": ["ORG_0001", "ORG_0001", "ORG_0001", "ORG_0001", "ORG_0001"],
                "Year": [datetime.now().year - 5, datetime.now().year - 4, datetime.now().year - 3, datetime.now().year - 2, datetime.now().year - 1],
                "Budget_Category": ["SIEM_Budget"] * 5,
                "Budget_Amount": [100000.0, 105000.0, 110000.0, 115000.0, 120000.0]
            })
            for cat in MODEL_NAMES: # Add dummy data for all categories
                if cat != "SIEM_Budget":
                    cat_dummy_df = pd.DataFrame({
                        "Org_ID": ["ORG_0001"] * 5,
                        "Year": [datetime.now().year - 5, datetime.now().year - 4, datetime.now().year - 3, datetime.now().year - 2, datetime.now().year - 1],
                        "Budget_Category": [cat] * 5,
                        "Budget_Amount": [50000.0 + i*1000 for i in range(5)]
                    })
                    dummy_history_df = pd.concat([dummy_history_df, cat_dummy_df], ignore_index=True)
            dummy_history_df.to_csv(budget_history_path, index=False)


        budget_roi_path = os.path.join(data_dir, "budget_roi.csv")
        if not os.path.exists(budget_roi_path):
            print(f"Creating dummy budget_roi.csv at {budget_roi_path}")
            dummy_roi_df = pd.DataFrame({
                "Org_ID": ["ORG_0001"] * 5,
                "Year": [datetime.now().year - 5, datetime.now().year - 4, datetime.now().year - 3, datetime.now().year - 2, datetime.now().year - 1],
                "ROI": [1.1, 1.2, 1.3, 1.25, 1.4]
            })
            dummy_roi_df.to_csv(budget_roi_path, index=False)

        credible_sources_path = os.path.join(data_dir, "credible_sources.json")
        if not os.path.exists(credible_sources_path):
            print(f"Creating dummy credible_sources.json at {credible_sources_path}")
            dummy_sources = {
                "Total_Budget": "https://example.com/dummy-total-budget",
                "Compliance_Score": "https://example.com/dummy-compliance-score"
            }
            with open(credible_sources_path, 'w') as f:
                json.dump(dummy_sources, f, indent=4)
        # --- End dummy file creation ---

        global loaded_ml_assets
        loaded_ml_assets = load_models_and_encoder(models_dir, encoders_dir)

        global loaded_historical_data
        loaded_historical_data = load_historical_data_and_sources(data_dir)

        print("ML models, encoder, and historical data loaded successfully.")
    except Exception as e:
        print(f"Failed to load ML assets or historical data at startup: {e}")
        raise RuntimeError("Application failed to start due to ML asset loading error.") from e

@app.post("/predict", response_model=PredictionResponse, status_code=status.HTTP_200_OK)
async def predict_budget(request: BudgetPredictionRequest):
    """
    Accepts a POST request with cybersecurity metrics and predicts
    budget allocations, providing historical context and credible sources.
    """
    try:
        industry_encoder = loaded_ml_assets.get('industry_encoder')
        if not industry_encoder:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Industry encoder not loaded. Server internal error."
            )

        # Use .dict() for Pydantic V1 compatibility or .model_dump() for Pydantic V2+
        # input_data_dict = request.model_dump() # For Pydantic V2+
        input_data_dict = request.dict() # For Pydantic V1

        processed_df = preprocess_input(
            input_data_dict,
            industry_encoder,
            TRAINING_FEATURES_ORDER
        )

        predictions = {}
        for model_name_base in MODEL_NAMES:
            model = loaded_ml_assets.get(model_name_base)
            if not model:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=f"Model for {model_name_base} not loaded. Server internal error."
                )
            prediction = model.predict(processed_df)[0]
            predictions[model_name_base] = max(0.0, float(prediction)) # Ensure non-negative

        # --- Historical Data and Explanations ---
        org_id = request.Org_ID
        budget_history_df = loaded_historical_data.get('budget_history')
        budget_roi_df = loaded_historical_data.get('budget_roi')
        credible_sources_data = loaded_historical_data.get('credible_sources')

        # Check if Org_ID exists in historical data before proceeding
        if org_id not in budget_history_df['Org_ID'].unique():
            # If not found, create dummy historical data for this Org_ID for demo purposes,
            # or raise a 404 error. Raising 404 is generally cleaner for production.
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Organization ID '{org_id}' not found in historical data. Please use an existing ID (e.g., ORG_0001)."
            )


        historical_budgets = get_org_historical_budgets(org_id, budget_history_df)
        historical_roi = get_org_historical_roi(org_id, budget_roi_df)
        
        budget_change_explanations = calculate_budget_changes(predictions, historical_budgets)
        overall_roi_analysis = analyze_overall_roi_trend(historical_roi)

        historical_data_response = {
            "budgets": historical_budgets,
            "roi": historical_roi,
            "overall_roi_analysis": overall_roi_analysis,
            "budget_change_explanations": budget_change_explanations
        }

        return PredictionResponse(
            predictions=predictions,
            historical_data=historical_data_response,
            credible_sources=credible_sources_data
        )

    except ValidationError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=e.errors()
        )
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    except HTTPException as e: # Catch HTTPExceptions from within the try block
        raise e
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An unexpected error occurred: {e}"
        )

# Optional: Run the app directly for development
if __name__ == "__main__":
    current_script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root_dir = os.path.join(current_script_dir, "..")

    models_dir_for_dummy_creation = os.path.join(project_root_dir, "models")
    encoders_dir_for_dummy_creation = os.path.join(project_root_dir, "encoders")
    data_dir_for_dummy_creation = os.path.join(project_root_dir, "data") # New for data directory

    os.makedirs(models_dir_for_dummy_creation, exist_ok=True)
    os.makedirs(encoders_dir_for_dummy_creation, exist_ok=True)
    os.makedirs(data_dir_for_dummy_creation, exist_ok=True)

    # To run: navigate to the 'app' directory first:
    # cd Budget_Optimiser/app
    # Then run: uvicorn main:app --reload
    uvicorn.run(app, host="0.0.0.0", port=8000)

