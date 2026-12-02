import streamlit as st
import pandas as pd
import joblib

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="LoanSense",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

model = joblib.load("loan_decision_tree_model.joblib")
features = joblib.load("loan_features.joblib")
classes = joblib.load("loan_classes.joblib")


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
.stApp {
    background-color: #F4F7FB;
}

.block-container {
    padding-top: 1.2rem;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0D1F38 0%, #142D4E 55%, #0A5C66 100%);
    border-right: 1px solid rgba(255, 255, 255, 0.1);
    box-shadow: 4px 0 20px rgba(13, 31, 56, 0.18);
}

[data-testid="stSidebar"] * {
    color: #F8FAFC;
}

[data-testid="stSidebar"] hr {
    border-color: rgba(255, 255, 255, 0.15);
    margin: 14px 0;
}

.sidebar-brand {
    background: rgba(255, 255, 255, 0.08);
    border: 1px solid rgba(255, 255, 255, 0.16);
    border-radius: 14px;
    padding: 16px;
    margin-bottom: 10px;
}

.sidebar-nav-active {
    background: linear-gradient(90deg, rgba(8, 126, 139, 0.75), rgba(10, 147, 150, 0.55));
    border-left: 4px solid #38BDF8;
    border-radius: 10px;
    padding: 11px 14px;
    font-weight: 600;
    font-size: 14px;
}

.sidebar-card {
    background: rgba(255, 255, 255, 0.07);
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 12px;
    padding: 14px;
    font-size: 13px;
    line-height: 1.55;
}

.factor-card {
    background: linear-gradient(160deg, #FFFFFF 0%, #F8FAFC 100%);
    padding: 24px;
    border-radius: 18px;
    border: 1px solid #E2E8F0;
    box-shadow: 0 10px 24px -8px rgba(20, 45, 78, 0.1);
    height: 185px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}

.factor-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 16px 30px -10px rgba(20, 45, 78, 0.16);
}

[data-testid="stForm"] {
    background-color: white;
    padding: 25px;
    border-radius: 15px;
    border: 1px solid #E2E8F0;
}

.stNumberInput label,
.stSelectbox label {
    color: #142D4E;
    font-weight: 600;
}

.stButton > button,
.stFormSubmitButton > button {
    background-color: #087E8B;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 25px;
    font-weight: 600;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background-color: #065F6B;
    color: white;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown("""
<div class="sidebar-brand">
<div style="font-size:24px;font-weight:800;letter-spacing:0.3px;">🏦 LoanSense</div>
<div style="font-size:12px;color:#BAE6FD;margin-top:4px;letter-spacing:1px;">ASSESS • ANALYZE • PREDICT</div>
</div>
""", unsafe_allow_html=True)

    st.markdown("<div style='font-size:11px;font-weight:700;letter-spacing:1.2px;color:#93C5FD;margin-bottom:6px;'>NAVIGATION</div>", unsafe_allow_html=True)
    st.markdown("<div class='sidebar-nav-active'>🏠 Loan Eligibility Assessment</div>", unsafe_allow_html=True)

    st.divider()

    st.markdown("<div style='font-size:11px;font-weight:700;letter-spacing:1.2px;color:#93C5FD;margin-bottom:6px;'>ELIGIBILITY SNAPSHOT</div>", unsafe_allow_html=True)
    st.markdown("""
<div class="sidebar-card" style="background:linear-gradient(145deg,rgba(255,255,255,0.11),rgba(8,126,139,0.16));border-color:rgba(186,230,253,0.25);">
<div style="padding:4px 0;border-bottom:1px solid rgba(255,255,255,0.1);">✨ <b>CIBIL Score</b> <span style="float:right;color:#BAE6FD;">300–900</span></div>
<div style="padding:6px 0;border-bottom:1px solid rgba(255,255,255,0.1);">💼 <b>Income & Tenure</b> <span style="float:right;color:#BAE6FD;">₹ & Yrs</span></div>
<div style="padding:6px 0;border-bottom:1px solid rgba(255,255,255,0.1);">🏠 <b>Total Assets</b> <span style="float:right;color:#BAE6FD;">4 Classes</span></div>
<div style="padding:4px 0;">👤 <b>Applicant Profile</b> <span style="float:right;color:#BAE6FD;">3 Factors</span></div>
</div>
""", unsafe_allow_html=True)

    st.divider()

    st.markdown("<div style='font-size:11px;font-weight:700;letter-spacing:1.2px;color:#93C5FD;margin-bottom:6px;'>ABOUT</div>", unsafe_allow_html=True)
    st.markdown("""
<div class="sidebar-card">
Evaluates applicant income, CIBIL score, loan terms, and asset values to estimate loan approval eligibility.
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown("""
<div style="background:linear-gradient(120deg,#142D4E,#087E8B);padding:30px 35px;border-radius:18px;margin-bottom:25px;">
<div style="color:#B9D7E8;font-size:13px;letter-spacing:2px;">SMART FINANCIAL ANALYSIS</div>
<div style="color:white;font-size:38px;font-weight:bold;margin-top:8px;">LoanSense 🏦</div>
<div style="color:#E0EDF5;font-size:20px;margin-top:8px;">Intelligent Loan Eligibility Prediction</div>
<div style="color:#C0D8E7;font-size:15px;margin-top:10px;">Assess. Analyze. Predict.</div>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# DASHBOARD INFORMATION CARDS
# --------------------------------------------------

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
<div class="factor-card" style="border-left:6px solid #087E8B;">
<div>
<div style="display:inline-block;background:#E0F2FE;color:#087E8B;font-size:12px;font-weight:700;padding:4px 10px;border-radius:999px;">📋 EVALUATION FACTORS</div>
<div style="color:#142D4E;font-size:20px;font-weight:800;margin-top:12px;">11 Financial & Personal Factors</div>
</div>
<div style="color:#64748B;font-size:13px;line-height:1.45;">Applicant profile assessment</div>
</div>
""", unsafe_allow_html=True)

with col2:
    st.markdown("""
<div class="factor-card" style="border-left:6px solid #167D4A;">
<div>
<div style="display:inline-block;background:#DCFCE7;color:#167D4A;font-size:12px;font-weight:700;padding:4px 10px;border-radius:999px;">💳 CREDIT ASSESSMENT</div>
<div style="color:#142D4E;font-size:20px;font-weight:800;margin-top:12px;">Income & Credit Profile</div>
</div>
<div style="color:#64748B;font-size:13px;line-height:1.45;">Assets, loan details and CIBIL score</div>
</div>
""", unsafe_allow_html=True)

with col3:
    st.markdown("""
<div class="factor-card" style="border-left:6px solid #F2A541;">
<div>
<div style="display:inline-block;background:#FEF3C7;color:#B45309;font-size:12px;font-weight:700;padding:4px 10px;border-radius:999px;">🔍 DECISION SUPPORT</div>
<div style="color:#142D4E;font-size:20px;font-weight:800;margin-top:12px;">Loan Eligibility</div>
</div>
<div style="color:#64748B;font-size:13px;line-height:1.45;">Predicts approval or rejection</div>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAN ASSESSMENT FORM
# --------------------------------------------------

st.markdown("## 📝 Loan Eligibility Assessment")

st.write(
    "Enter the applicant's personal and financial "
    "information to evaluate loan eligibility."
)

with st.form("loan_assessment_form"):

    st.markdown("### 👤 Applicant Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        dependents = st.number_input(
            "Number of Dependents",
            min_value=0,
            max_value=10,
            value=2
        )

    with col2:
        education = st.selectbox(
            "Education",
            ["Graduate", "Not Graduate"]
        )

    with col3:
        employment = st.selectbox(
            "Self Employed",
            ["No", "Yes"]
        )

    st.divider()

    st.markdown("### 💰 Financial Information")

    col1, col2 = st.columns(2)

    with col1:
        income = st.number_input(
            "Annual Income (₹)",
            min_value=0,
            value=500000,
            step=10000
        )

        loan_amount = st.number_input(
            "Loan Amount (₹)",
            min_value=0,
            value=1000000,
            step=10000
        )

        loan_term = st.number_input(
            "Loan Term (Years)",
            min_value=1,
            max_value=30,
            value=10
        )

        cibil_score = st.number_input(
            "CIBIL Score",
            min_value=300,
            max_value=900,
            value=750
        )

    with col2:
        residential_assets = st.number_input(
            "Residential Assets Value (₹)",
            min_value=0,
            value=1000000,
            step=10000
        )

        commercial_assets = st.number_input(
            "Commercial Assets Value (₹)",
            min_value=0,
            value=500000,
            step=10000
        )

        luxury_assets = st.number_input(
            "Luxury Assets Value (₹)",
            min_value=0,
            value=1000000,
            step=10000
        )

        bank_assets = st.number_input(
            "Bank Asset Value (₹)",
            min_value=0,
            value=500000,
            step=10000
        )

    submit = st.form_submit_button(
        "🔍 Predict Loan Eligibility",
        use_container_width=True
    )


# --------------------------------------------------
# PREDICTION POPUP
# --------------------------------------------------

@st.dialog("LoanSense | Prediction Result", width="large")
def show_prediction(result):

    if result == "Approved":

        st.success("Loan Application Approved")

        st.markdown("""
<div style="background:#E8F5EE;padding:25px;border-radius:15px;text-align:center;border:1px solid #B7E1C5;">
<h1 style="color:#167D4A;">✓ Approved</h1>
<h3 style="color:#14532D;">Positive Eligibility Prediction</h3>
<p style="color:#476B55;">Based on the information provided, the model predicts that the applicant is eligible for loan approval.</p>
</div>
""", unsafe_allow_html=True)

        st.balloons()

    else:

        st.error("Loan Application Rejected")

        st.markdown("""
<div style="background:#FCECEC;padding:25px;border-radius:15px;text-align:center;border:1px solid #F2B8B5;">
<h1 style="color:#C0392B;">✕ Rejected</h1>
<h3 style="color:#922B21;">Negative Eligibility Prediction</h3>
<p style="color:#7B4542;">Based on the information provided, the model predicts that the applicant may not be eligible for loan approval.</p>
</div>
""", unsafe_allow_html=True)

    st.info(
        "This is a machine learning prediction for "
        "educational purposes only. It does not represent "
        "an actual bank lending decision."
    )

    if st.button("Close", use_container_width=True):
        st.rerun()


# --------------------------------------------------
# PROCESS PREDICTION
# --------------------------------------------------

if submit:

    education_encoded = (
        0 if education == "Graduate" else 1
    )

    employment_encoded = (
        1 if employment == "Yes" else 0
    )

    input_data = {
        " no_of_dependents": dependents,
        " education": education_encoded,
        " self_employed": employment_encoded,
        " income_annum": income,
        " loan_amount": loan_amount,
        " loan_term": loan_term,
        " cibil_score": cibil_score,
        " residential_assets_value": residential_assets,
        " commercial_assets_value": commercial_assets,
        " luxury_assets_value": luxury_assets,
        " bank_asset_value": bank_assets
    }

    input_df = pd.DataFrame(
        [input_data],
        columns=features
    )

    prediction = model.predict(input_df)[0]

    result = str(classes[int(prediction)]).strip()

    show_prediction(result)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    "<div style='text-align:center;color:#64748B;"
    "font-size:13px;'>"
    "LoanSense 🏦 | Intelligent Loan Eligibility Prediction"
    "<br>Machine Learning Based Financial Assessment"
    "</div>",
    unsafe_allow_html=True
)