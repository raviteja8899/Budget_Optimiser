# generate_iam_data.py
import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta

# Define the project root, assuming this script is in 'scripts/'
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
os.makedirs(DATA_DIR, exist_ok=True)

OUTPUT_FILE = os.path.join(DATA_DIR, "iam_data.xlsx")
NUM_USERS = 1000

# Seed for reproducibility
np.random.seed(42)

# Dummy Data Generation
user_ids = [f"U{i:05d}" for i in range(NUM_USERS)]
usernames = [f"user_{i}" for i in range(NUM_USERS)]
emails = [f"user_{i}@example.com" for i in range(NUM_USERS)]
departments = np.random.choice(["IT", "HR", "Finance", "Sales", "Marketing", "Engineering", "Operations", "Legal"], size=NUM_USERS)
primary_roles = np.random.choice(["Employee", "Manager", "Admin", "Developer", "Analyst", "Executive"], size=NUM_USERS, p=[0.5, 0.2, 0.1, 0.1, 0.05, 0.05])

# Simulate assigned applications
applications_list = ["CRM", "ERP", "HRIS", "DevOps Tools", "Marketing Suite", "Finance App", "Cloud Console", "Email"]
assigned_applications = []
for _ in range(NUM_USERS):
    num_apps = np.random.randint(1, 5)
    assigned_apps = np.random.choice(applications_list, size=num_apps, replace=False).tolist()
    assigned_applications.append(", ".join(assigned_apps))

mfa_enabled = np.random.choice(["Yes", "No"], size=NUM_USERS, p=[0.85, 0.15]) # Most users have MFA
account_status = np.random.choice(["Active", "Inactive", "Locked"], size=NUM_USERS, p=[0.9, 0.08, 0.02])
privileged_access = np.random.choice(["Yes", "No"], size=NUM_USERS, p=[0.1, 0.9]) # Fewer privileged users

# Generate realistic last login dates
today = datetime.now()
last_logins = []
for status in account_status:
    if status == "Active":
        days_ago = np.random.randint(0, 90) # Last login within last 3 months
    elif status == "Inactive":
        days_ago = np.random.randint(91, 730) # Last login 3 months to 2 years ago
    else: # Locked
        days_ago = np.random.randint(1, 365) # Last login within last year, but account locked
    last_logins.append(today - timedelta(days=days_ago))

# Create DataFrame
df_iam = pd.DataFrame({
    "User ID": user_ids,
    "Username": usernames,
    "Email": emails,
    "Department": departments,
    "Primary Role": primary_roles,
    "Assigned Applications": assigned_applications,
    "MFA Enabled": mfa_enabled,
    "Last Login Date": last_logins,
    "Account Status": account_status,
    "Privileged Access": privileged_access
})

# Save to Excel
try:
    df_iam.to_excel(OUTPUT_FILE, index=False, engine='xlsxwriter')
    print(f"✅ Dummy IAM data generated successfully and saved to: {OUTPUT_FILE}")
    print(f"Generated {NUM_USERS} user records.")
except Exception as e:
    print(f"Error saving IAM data to Excel: {e}")

