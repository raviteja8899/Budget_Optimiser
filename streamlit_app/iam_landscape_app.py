# streamlit_app/iam_landscape_app.py

import streamlit as st
import pandas as pd
import os

# Define the project root, assuming this script is in 'streamlit_app/'
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
IAM_DATA_FILE = os.path.join(DATA_DIR, "iam_data.xlsx")

st.set_page_config(
    page_title="IAM Landscape Overview",
    page_icon="👤",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better aesthetics
st.markdown("""
<style>
    .main .block-container {
        padding-left: 2rem;
        padding-right: 2rem;
        padding-top: 1rem;
        padding-bottom: 1rem;
    }
    .stTable {
        font-size: 0.9em;
    }
    .stTabs [data-baseweb="tab-list"] button {
        font-size: 1.1em;
        padding: 0.75rem 1rem;
    }
    .stMarkdown h3 {
        color: #1E90FF;
    }
    .stDataFrame {
        font-size: 0.9em;
    }
    /* Style for metric boxes (optional, depending on summary metrics) */
    .metric-card {
        background-color: #f0f8ff; /* Light blue background */
        border-left: 5px solid #1E90FF; /* Blue border */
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
        color: #1E90FF; /* Blue color for numbers */
    }
</style>
""", unsafe_allow_html=True)

st.title("👤 IAM Landscape Overview")
st.markdown("Explore the identity and access management posture of your organization.")

@st.cache_data # Cache data loading for performance
def load_iam_data():
    """Loads IAM data from the Excel file."""
    try:
        df = pd.read_excel(IAM_DATA_FILE)
        return df
    except FileNotFoundError:
        st.error(f"Error: IAM data file not found at {IAM_DATA_FILE}. Please run `generate_iam_data.py` first.")
        return pd.DataFrame() # Return empty DataFrame on error
    except Exception as e:
        st.error(f"Error loading IAM data: {e}")
        return pd.DataFrame()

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

