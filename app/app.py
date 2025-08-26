# streamlit_app/app.py

import streamlit as st
import requests
import json
import pandas as pd
import os # <--- ADDED: Import os for path handling

# --- Paths Configuration (for data files outside of streamlit_app) ---
# Get the absolute path to the project root directory, assuming this script is in 'streamlit_app/'
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

# FastAPI endpoint URL
FASTAPI_URL = "http://127.0.0.1:8000/predict"

# IAM Data File Path (used by IAM Landscape tab)
IAM_DATA_FILE = os.path.join(DATA_DIR, "iam_data.xlsx")

st.set_page_config(
    page_title="Cybersecurity Insights Platform", # Updated title for combined app
    page_icon="🛡️", # Updated icon
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better aesthetics and responsiveness (consolidated)
st.markdown("""
<style>
    .main .block-container {
        padding-left: 2rem;
        padding-right: 2rem;
        padding-top: 1rem;
        padding-bottom: 1rem;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        padding: 0.75rem 1.5rem;
        border-radius: 0.5rem;
        border: none;
        font-weight: bold;
        transition: all 0.2s ease-in-out;
    }
    .stButton>button:hover {
        background-color: #45a049;
        box-shadow: 0 4px 8px 0 rgba(0,0,0,0.2);
    }
    .stTabs [data-baseweb="tab-list"] button {
        font-size: 1.1em;
        padding: 0.75rem 1rem;
    }
    .stTabs [data-baseweb="tab-list"] button div[data-testid="stMarkdownContainer"] p {
        font-weight: bold;
    }
    .stMarkdown h3 {
        color: #2F80ED;
    }
    .stMarkdown hr {
        border-top: 1px solid #eee;
    }
    .metric-box {
        background-color: #f0f2f6;
        border-radius: 0.75rem;
        padding: 1rem;
        margin-bottom: 1rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .metric-box h4 {
        color: #333;
        margin-bottom: 0.5rem;
    }
    .metric-box p {
        font-size: 1.25rem;
        font-weight: bold;
        color: #007bff;
    }
    .stSuccess {
        background-color: #e6ffe6;
        border-left: 5px solid #4CAF50;
        padding: 10px;
        border-radius: 5px;
    }
    .stWarning {
        background-color: #fff3e6;
        border-left: 5px solid #ff9800;
        padding: 10px;
        border-radius: 5px;
    }
    .stError {
        background-color: #ffe6e6;
        border-left: 5px solid #f44336;
        padding: 10px;
        border-radius: 5px;
    }
    .metric-card { /* IAM specific card style */
        background-color: #f0f8ff;
        border-left: 5px solid #1E90FF;
        border-radius: 8px;
        padding: 15px;
        margin-bottom: 10px;
        box-shadow: 0 2px 5px rgba(0,0,0,0.1);
    }
    .metric-card p {
        margin: 0;
        font-size: 1.0em;
        color: #333;
    }
    .metric-card .big-number {
        font-size: 2.0em;
        font-weight: bold;
        color: #1E90FF;
    }
</style>
""", unsafe_allow_html=True)

# --- Function to load IAM data (moved here) ---
@st.cache_data # Cache data loading for performance
def load_iam_data():
    """Loads IAM data from the Excel file."""
    try:
        df = pd.read_excel(IAM_DATA_FILE)
        return df
    except FileNotFoundError:
        st.error(f"Error: IAM data file not found at {IAM_DATA_FILE}. Please run `generate_iam_data.py` first from the `scripts/` directory.")
        return pd.DataFrame() # Return empty DataFrame on error
    except Exception as e:
        st.error(f"Error loading IAM data: {e}. Ensure 'openpyxl' is installed (pip install openpyxl).")
        return pd.DataFrame()


# --- Create Tabs ---
tab1, tab2 = st.tabs(["🔒 Budget Optimizer", "👤 IAM Landscape"])

with tab1:
    st.title("🔒 Cybersecurity Budget Optimizer")
    st.markdown("Optimize your cybersecurity spending across various categories based on key organizational and security metrics.")

    # --- Sidebar for input features ---
    st.sidebar.header("Input Metrics")

    st.sidebar.subheader("Organizational & Overall Budget")
    org_id = st.sidebar.text_input("Organization ID", "ORG_0001", help="Unique identifier for the organization.")
    total_budget = st.sidebar.number_input("Total Cybersecurity Budget ($)", min_value=100000.0, max_value=10000000.0, value=5000000.0, step=100000.0)
    industry_sector = st.sidebar.selectbox("Industry Sector", [
        "Finance", "Healthcare", "Technology", "Retail", "Manufacturing",
        "Government", "Energy", "Telecom", "Education", "Transportation"
    ], index=2) # Default to Technology

    st.sidebar.subheader("Security Posture & Performance")
    compliance_score = st.sidebar.slider("Compliance Score (0-100)", 0.0, 100.0, 85.0)
    mttd = st.sidebar.slider("Mean Time To Detect (MTTD) (hours)", 1.0, 72.0, 5.0)
    mttr = st.sidebar.slider("Mean Time To Respond (MTTR) (hours)", 1.0, 168.0, 24.0)
    phishing_incidents = st.sidebar.slider("Phishing Incidents (past year)", 0, 500, 20)
    malware_detections = st.sidebar.slider("Malware Detections (past year)", 0, 1000, 50)
    dlp_violations = st.sidebar.slider("DLP Violations (past year)", 0, 300, 5)
    siem_alerts = st.sidebar.slider("SIEM Alerts (daily avg.)", 100, 10000, 500)
    edr_threats_blocked = st.sidebar.slider("EDR Threats Blocked (past year)", 0, 5000, 150)

    st.sidebar.subheader("Capabilities & Exposure")
    skill_gap_index = st.sidebar.slider("Skill Gap Index (0-10)", 0.0, 10.0, 3.0)
    tool_utilization_score = st.sidebar.slider("Tool Utilization Score (0-100)", 0.0, 100.0, 75.0)
    process_maturity_level = st.sidebar.slider("Process Maturity Level (0-5)", 0.0, 5.0, 3.5)
    ransomware_exposure = st.sidebar.slider("Ransomware Exposure (0-100)", 0.0, 100.0, 40.0)
    patch_compliance_rate = st.sidebar.slider("Patch Compliance Rate (0-100)", 0.0, 100.0, 90.0)
    cloud_misconfigurations = st.sidebar.slider("Cloud Misconfigurations (count)", 0, 200, 10)
    zero_trust_adoption_level = st.sidebar.slider("Zero Trust Adoption Level (0-100)", 0.0, 100.0, 60.0)
    data_classification_coverage = st.sidebar.slider("Data Classification Coverage (0-100)", 0.0, 100.0, 80.0)

    st.sidebar.subheader("Historical Trends")
    avg_budget_last5y = st.sidebar.number_input("Avg Budget Last 5Y ($)", min_value=0.0, max_value=10000000.0, value=4500000.0, step=100000.0)
    avg_roi_last5y = st.sidebar.number_input("Avg ROI Last 5Y", min_value=0.0, max_value=5.0, value=1.2, step=0.1)


    # --- Main content area for Budget Optimizer ---
    if st.button("Get Budget Predictions"):
        with st.spinner("Calculating optimal budget allocations..."):
            input_data = {
                "Org_ID": org_id,
                "Total_Budget": total_budget,
                "Compliance_Score": compliance_score,
                "MTTD": mttd,
                "MTTR": mttr,
                "Phishing_Incidents": phishing_incidents,
                "Malware_Detections": malware_detections,
                "DLP_Violations": dlp_violations,
                "SIEM_Alerts": siem_alerts,
                "EDR_Threats_Blocked": edr_threats_blocked,
                "Skill_Gap_Index": skill_gap_index,
                "Tool_Utilization_Score": tool_utilization_score,
                "Process_Maturity_Level": process_maturity_level,
                "Ransomware_Exposure": ransomware_exposure,
                "Industry_Sector": industry_sector,
                "Patch_Compliance_Rate": patch_compliance_rate,
                "Cloud_Misconfigurations": cloud_misconfigurations,
                "Zero_Trust_Adoption_Level": zero_trust_adoption_level,
                "Data_Classification_Coverage": data_classification_coverage,
                "Avg_Budget_Last5Y": avg_budget_last5y,
                "Avg_ROI_Last5Y": avg_roi_last5y
            }

            try:
                response = requests.post(FASTAPI_URL, json=input_data)
                response.raise_for_status() # Raise an exception for HTTP errors (4xx or 5xx)
                result = response.json()

                st.success("✅ Predictions Generated Successfully!")

                col1_pred, col2_expl = st.columns(2) # Renamed columns for clarity

                with col1_pred:
                    st.subheader("📊 Predicted Budget Allocations")
                    # Bar Chart Visualization
                    predictions_df = pd.DataFrame(result["predictions"].items(), columns=["Budget Category", "Amount"])
                    predictions_df = predictions_df.set_index("Budget Category")
                    st.bar_chart(predictions_df)
                    
                    # Detailed list below the chart
                    for category, amount in result["predictions"].items():
                        st.markdown(f"**{category}:** ${amount:,.2f}")

                with col2_expl:
                    st.subheader("📜 Budget Change Explanations")
                    for category, explanation in result["historical_data"]["budget_change_explanations"].items():
                        st.markdown(f"**{category}:**")
                        st.text(explanation)
                    
                    st.markdown("---")
                    st.subheader("📈 Overall ROI Trend Analysis")
                    roi_analysis = result["historical_data"]["overall_roi_analysis"]
                    if roi_analysis["trend_summary"]:
                        st.markdown(roi_analysis["trend_summary"])
                        if roi_analysis["start_year"] and roi_analysis["end_year"]:
                            st.markdown(f"*(From {roi_analysis['start_year']} to {roi_analysis['end_year']}. Average ROI: {roi_analysis['avg_roi_period']:.2f})*")
                    else:
                        st.info("No historical ROI data for trend analysis.")

                st.markdown("---")
                st.subheader("🔗 Credible Sources")
                for factor, url in result["credible_sources"].items():
                    st.markdown(f"- **{factor}:** [Link]({url})")

            except requests.exceptions.ConnectionError:
                st.error("❌ API Connection Error: Could not connect to the FastAPI server. Please ensure the server is running at `http://127.0.0.1:8000`.")
            except requests.exceptions.HTTPError as e:
                st.error(f"❌ API Error Response: {e}")
                st.error(f"Detail: {e.response.json().get('detail', 'No detail provided')}")
            except json.JSONDecodeError:
                st.error("❌ API Response Error: Could not decode JSON. The API might have returned an invalid response.")
            except Exception as e:
                st.error(f"An unexpected error occurred: {e}")

with tab2:
    st.title("👤 IAM Landscape Overview")
    st.markdown("Explore the identity and access management posture of your organization.")

    df_iam = load_iam_data()

    if not df_iam.empty:
        st.markdown("### 📋 All Users and Their Attributes")

        # --- Search and Filter Options ---
        col_search, col_dept_filter, col_role_filter = st.columns([2, 1, 1])

        with col_search:
            search_query = st.text_input("Search User (ID, Username, Email)", "").lower()
        
        with col_dept_filter:
            selected_department = st.selectbox("Filter by Department", ["All"] + list(df_iam["Department"].unique()))
        
        with col_role_filter:
            selected_role = st.selectbox("Filter by Primary Role", ["All"] + list(df_iam["Primary Role"].unique()))

        filtered_df = df_iam.copy()

        # Apply search filter
        if search_query:
            filtered_df = filtered_df[
                filtered_df["User ID"].str.lower().str.contains(search_query) |
                filtered_df["Username"].str.lower().str.contains(search_query) |
                filtered_df["Email"].str.lower().str.contains(search_query)
            ]

        # Apply department filter
        if selected_department != "All":
            filtered_df = filtered_df[filtered_df["Department"] == selected_department]

        # Apply role filter
        if selected_role != "All":
            filtered_df = filtered_df[filtered_df["Primary Role"] == selected_role]

        st.info(f"Displaying {len(filtered_df)} out of {len(df_iam)} total users.")

        # Display the filtered DataFrame
        st.dataframe(filtered_df, use_container_width=True)

        st.markdown("---")
        st.markdown("### 📊 Key IAM Metrics")

        # --- Summary Metrics ---
        total_users = len(df_iam)
        mfa_enabled_count = df_iam[df_iam["MFA Enabled"] == "Yes"].shape[0]
        privileged_users_count = df_iam[df_iam["Privileged Access"] == "Yes"].shape[0]
        inactive_users_count = df_iam[df_iam["Account Status"] == "Inactive"].shape[0]

        metrics_col1, metrics_col2, metrics_col3, metrics_col4 = st.columns(4)

        with metrics_col1:
            st.markdown(f"""
            <div class="metric-card">
                <p>Total Users</p>
                <p class="big-number">{total_users}</p>
            </div>
            """, unsafe_allow_html=True)
        with metrics_col2:
            st.markdown(f"""
            <div class="metric-card">
                <p>MFA Enabled</p>
                <p class="big-number">{mfa_enabled_count}</p>
            </div>
            """, unsafe_allow_html=True)
        with metrics_col3:
            st.markdown(f"""
            <div class="metric-card">
                <p>Privileged Accounts</p>
                <p class="big-number">{privileged_users_count}</p>
            </div>
            """, unsafe_allow_html=True)
        with metrics_col4:
            st.markdown(f"""
            <div class="metric-card">
                <p>Inactive Accounts</p>
                <p class="big-number">{inactive_users_count}</p>
            </div>
            """, unsafe_allow_html=True)
        
        # --- Distribution Charts ---
        st.markdown("### 📈 IAM Distributions")
        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            st.subheader("Users by Department")
            dept_counts = df_iam["Department"].value_counts().reset_index()
            dept_counts.columns = ["Department", "Count"]
            st.bar_chart(dept_counts.set_index("Department"))

        with chart_col2:
            st.subheader("Users by Primary Role")
            role_counts = df_iam["Primary Role"].value_counts().reset_index()
            role_counts.columns = ["Role", "Count"]
            st.bar_chart(role_counts.set_index("Role"))

        st.markdown("---")
        st.info("This IAM Landscape provides a snapshot of user identities, their roles, access, and status within the organization.")

