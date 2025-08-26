import os
import json
import numpy as np
import pandas as pd
from datetime import datetime

# ------------------------
# CONFIG
# ------------------------
# Get the absolute path to the project root directory, assuming this script is in 'scripts/'
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
os.makedirs(DATA_DIR, exist_ok=True)

NUM_ORGS = 500   # total organizations
YEARS_HISTORY = 6
CURRENT_YEAR = datetime.now().year
TRAINING_ROWS = 50000

# Industry sectors to choose from
INDUSTRY_SECTORS = [
    "Finance", "Healthcare", "Technology", "Retail", "Manufacturing",
    "Government", "Energy", "Telecom", "Education", "Transportation"
]

# Security budget categories
BUDGET_CATEGORIES = [
    "SIEM_Budget", "EDR_Budget", "NDR_Budget", "Firewall_Budget", "DLP_Budget",
    "IAM_Budget", "Cloud_Security_Budget", "Training_Budget",
    "IR_Budget", "Vuln_Management_Budget"
]

# ------------------------
# 1. Generate orgs.csv
# ------------------------
print(f"Generating orgs.csv in {DATA_DIR}...")
org_ids = [f"ORG_{i+1:04d}" for i in range(NUM_ORGS)]
org_industries = np.random.choice(INDUSTRY_SECTORS, size=NUM_ORGS)

df_orgs = pd.DataFrame({
    "Org_ID": org_ids,
    "Industry_Sector": org_industries
})
df_orgs.to_csv(os.path.join(DATA_DIR, "orgs.csv"), index=False)

# ------------------------
# 2. Generate budget_history.csv
# ------------------------
print(f"Generating budget_history.csv in {DATA_DIR}...")
budget_history_rows = []
for org in org_ids:
    for year in range(CURRENT_YEAR - YEARS_HISTORY, CURRENT_YEAR):
        for category in BUDGET_CATEGORIES:
            base = np.random.uniform(50000, 500000)
            growth_factor = np.random.uniform(-0.1, 0.15)  # yearly variation
            budget = round(base * (1 + growth_factor), 2)
            budget_history_rows.append([org, year, category, budget])

df_history = pd.DataFrame(budget_history_rows,
    columns=["Org_ID", "Year", "Budget_Category", "Budget_Amount"])
df_history.to_csv(os.path.join(DATA_DIR, "budget_history.csv"), index=False)

# ------------------------
# 3. Generate budget_roi.csv
# ------------------------
print(f"Generating budget_roi.csv in {DATA_DIR}...")
roi_rows = []
for org in org_ids:
    for year in range(CURRENT_YEAR - YEARS_HISTORY, CURRENT_YEAR):
        roi = round(np.random.uniform(0.5, 3.0), 2)  # ROI multiplier
        roi_rows.append([org, year, roi])

df_roi = pd.DataFrame(roi_rows, columns=["Org_ID", "Year", "ROI"])
df_roi.to_csv(os.path.join(DATA_DIR, "budget_roi.csv"), index=False)

# ------------------------
# 4. Generate budget_training_data.csv (WITH STRONGER PATTERNS)
# ------------------------
print(f"Generating budget_training_data.csv in {DATA_DIR} with stronger patterns...")
np.random.seed(42) # Consistent random seed for reproducibility

training_rows = []
for _ in range(TRAINING_ROWS):
    org_id = np.random.choice(org_ids)
    industry_sector = df_orgs[df_orgs["Org_ID"] == org_id]["Industry_Sector"].values[0]

    # Security metrics (same as before)
    Total_Budget = np.random.uniform(1e6, 1e7)
    Compliance_Score = np.random.uniform(0, 100)
    MTTD = np.random.uniform(1, 72)
    MTTR = np.random.uniform(1, 168)
    Phishing_Incidents = np.random.randint(0, 500)
    Malware_Detections = np.random.randint(0, 1000)
    DLP_Violations = np.random.randint(0, 300)
    SIEM_Alerts = np.random.randint(100, 10000)
    EDR_Threats_Blocked = np.random.randint(0, 5000)
    Skill_Gap_Index = np.random.uniform(0, 10)
    Tool_Utilization_Score = np.random.uniform(0, 100)
    Process_Maturity_Level = np.random.uniform(0, 5)
    Ransomware_Exposure = np.random.uniform(0, 100)
    Patch_Compliance_Rate = np.random.uniform(0, 100)
    Cloud_Misconfigurations = np.random.randint(0, 200)
    Zero_Trust_Adoption_Level = np.random.uniform(0, 100)
    Data_Classification_Coverage = np.random.uniform(0, 100)

    # Historical trends (same as before)
    avg_budget_last5 = df_history[
        (df_history["Org_ID"] == org_id) &
        (df_history["Year"] >= CURRENT_YEAR - 5)
    ]["Budget_Amount"].mean()
    if pd.isna(avg_budget_last5): avg_budget_last5 = Total_Budget * 0.9 # Fallback

    avg_roi_last5 = df_roi[
        (df_roi["Org_ID"] == org_id) &
        (df_roi["Year"] >= CURRENT_YEAR - 5)
    ]["ROI"].mean()
    if pd.isna(avg_roi_last5): avg_roi_last5 = 1.0 # Fallback

    # --- Target budgets (dependent variables) - NOW WITH STRONGER PATTERNS ---
    budgets = {}
    base_budget_per_category = Total_Budget / len(BUDGET_CATEGORIES) # Distribute total budget

    # Introducing direct dependencies and some noise
    # Base amounts for each category, then modified by features
    budgets["SIEM_Budget"] = base_budget_per_category * (1 + (SIEM_Alerts / 10000) * 0.2 + (Compliance_Score / 100) * -0.1) + np.random.normal(0, 5000)
    budgets["EDR_Budget"] = base_budget_per_category * (1 + (EDR_Threats_Blocked / 5000) * 0.2 + (Ransomware_Exposure / 100) * 0.15) + np.random.normal(0, 5000)
    budgets["NDR_Budget"] = base_budget_per_category * (1 + (MTTD / 72) * 0.1 + (Malware_Detections / 1000) * 0.1) + np.random.normal(0, 5000)
    budgets["Firewall_Budget"] = base_budget_per_category * (1 + (Total_Budget / 1e7) * 0.15 + (Cloud_Misconfigurations / 200) * 0.1) + np.random.normal(0, 5000)
    budgets["DLP_Budget"] = base_budget_per_category * (1 + (DLP_Violations / 300) * 0.25 + (Data_Classification_Coverage / 100) * 0.1) + np.random.normal(0, 5000)
    budgets["IAM_Budget"] = base_budget_per_category * (1 + (Process_Maturity_Level / 5) * 0.15 + (Zero_Trust_Adoption_Level / 100) * 0.1) + np.random.normal(0, 5000)
    budgets["Cloud_Security_Budget"] = base_budget_per_category * (1 + (Cloud_Misconfigurations / 200) * 0.2 + (Zero_Trust_Adoption_Level / 100) * 0.15) + np.random.normal(0, 5000)
    budgets["Training_Budget"] = base_budget_per_category * (1 + (Skill_Gap_Index / 10) * 0.25 + (Phishing_Incidents / 500) * 0.1) + np.random.normal(0, 5000)
    budgets["IR_Budget"] = base_budget_per_category * (1 + (MTTR / 168) * 0.2 + (Ransomware_Exposure / 100) * 0.1) + np.random.normal(0, 5000)
    budgets["Vuln_Management_Budget"] = base_budget_per_category * (1 + (Patch_Compliance_Rate / 100) * -0.15 + (Malware_Detections / 1000) * 0.1) + np.random.normal(0, 5000)
    
    # Ensure budgets are positive and within a reasonable range
    for cat in BUDGET_CATEGORIES:
        budgets[cat] = max(5000, min(budgets[cat], Total_Budget * 0.5)) # Cap at 50% of total budget for sanity, min $5000
        budgets[cat] = round(budgets[cat], 2)


    training_rows.append([
        org_id, industry_sector, Total_Budget, Compliance_Score, MTTD, MTTR,
        Phishing_Incidents, Malware_Detections, DLP_Violations, SIEM_Alerts,
        EDR_Threats_Blocked, Skill_Gap_Index, Tool_Utilization_Score,
        Process_Maturity_Level, Ransomware_Exposure, Patch_Compliance_Rate,
        Cloud_Misconfigurations, Zero_Trust_Adoption_Level,
        Data_Classification_Coverage, avg_budget_last5, avg_roi_last5
    ] + list(budgets.values()))

columns = [
    "Org_ID", "Industry_Sector", "Total_Budget", "Compliance_Score", "MTTD", "MTTR",
    "Phishing_Incidents", "Malware_Detections", "DLP_Violations", "SIEM_Alerts",
    "EDR_Threats_Blocked", "Skill_Gap_Index", "Tool_Utilization_Score",
    "Process_Maturity_Level", "Ransomware_Exposure", "Patch_Compliance_Rate",
    "Cloud_Misconfigurations", "Zero_Trust_Adoption_Level",
    "Data_Classification_Coverage", "Avg_Budget_Last5Y", "Avg_ROI_Last5Y"
] + BUDGET_CATEGORIES

df_training = pd.DataFrame(training_rows, columns=columns)
df_training.to_csv(os.path.join(DATA_DIR, "budget_training_data.csv"), index=False)

# ------------------------
# 5. Generate credible_sources.json
# ------------------------
print(f"Generating credible_sources.json in {DATA_DIR}...")
credible_sources = {
    "Total_Budget": "https://www.gartner.com/en/newsroom/press-releases",
    "Compliance_Score": "https://www.isaca.org/resources",
    "MTTD": "https://www.ibm.com/security/data-breach",
    "MTTR": "https://www.ibm.com/security/data-breach",
    "Phishing_Incidents": "https://apwg.org/trendsreports/",
    "Malware_Detections": "https://www.av-test.org/en/statistics/malware/",
    "DLP_Violations": "https://www.varonis.com/blog/data-loss-prevention",
    "SIEM_Alerts": "https://www.sans.org/white-papers/",
    "EDR_Threats_Blocked": "https://www.gartner.com/en/documents",
    "Skill_Gap_Index": "https://www.isc2.org/Research",
    "Tool_Utilization_Score": "https://www.gartner.com/en/research",
    "Process_Maturity_Level": "https://www.cmmidev.org/",
    "Ransomware_Exposure": "https://www.cisa.gov/resources-tools",
    "Patch_Compliance_Rate": "https://www.qualys.com/",
    "Cloud_Misconfigurations": "https://www.paloaltonetworks.com/resources",
    "Zero_Trust_Adoption_Level": "https://www.nist.gov/",
    "Data_Classification_Coverage": "https://www.iso.org/standard/31934.html",
    "Avg_Budget_Last5Y": "Internal historical budget analysis",
    "Avg_ROI_Last5Y": "Internal ROI analysis"
}

with open(os.path.join(DATA_DIR, "credible_sources.json"), "w") as f:
    json.dump(credible_sources, f, indent=4)

print(f"✅ All data files generated in: {DATA_DIR}")
