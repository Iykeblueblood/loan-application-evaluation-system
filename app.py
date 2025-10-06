import streamlit as st
import matplotlib.pyplot as plt
import re

# --- Core Logic Functions (Framework Agnostic) ---

# RAG (Retrieval-Augmented Generation) System
def setup_rag_retriever():
    knowledge_base = {}
    try:
        with open("corpus.txt", "r") as f:
            text = f.read()
        sections = re.findall(r'\[([A-Z_]+)\]\n(.*?)(?=\n\[[A-Z_]+\]|$)', text, re.DOTALL)
        for key, content in sections:
            knowledge_base[key.strip()] = content.strip()
    except FileNotFoundError:
        knowledge_base["ERROR"] = "Could not find corpus.txt. Summaries are unavailable."
    return knowledge_base

def retrieve_and_summarize(facts, eligibility_status):
    summary_parts = []
    status_key = eligibility_status.upper().replace(" ", "_")
    if status_key in knowledge_base:
        summary_parts.append(knowledge_base[status_key])
    
    fact_to_key_map = {
        "high_risk_dti": "HIGH_RISK_DTI",
        "moderate_risk_dti": "MODERATE_RISK_DTI",
        "high_risk_credit": "HIGH_RISK_CREDIT",
        "very_high_risk_credit": "VERY_HIGH_RISK_CREDIT",
        "moderate_risk_credit": "MODERATE_RISK_CREDIT",
        "high_risk_income": "HIGH_RISK_INCOME",
        "less_stable_employment": "LESS_STABLE_EMPLOYMENT",
        "high_risk_down_payment": "HIGH_RISK_DOWN_PAYMENT"
    }
    
    added_reasons_header = False
    for fact in fact_to_key_map:
        if fact in facts:
            if not added_reasons_header:
                summary_parts.append("\n--- Key Factors ---")
                added_reasons_header = True
            summary_parts.append(knowledge_base.get(fact_to_key_map[fact], ""))
            
    return "\n\n".join(filter(None, summary_parts))

# Rule-Based Expert System (Forward Chaining)
def forward_chaining(facts):
    rules = [
        # THIS IS THE CORRECTED RULE
        {"conditions": ["stable_employment", "sufficient_income"], "conclusion": "income_ok"},
        
        {"conditions": ["unstable_income"], "conclusion": "high_risk_income"},
        {"conditions": ["employed_for_2_plus_years"], "conclusion": "stable_employment"},
        {"conditions": ["employed_for_less_than_2_years"], "conclusion": "less_stable_employment"},
        {"conditions": ["self_employed_with_consistent_income"], "conclusion": "stable_employment"},
        {"conditions": ["self_employed_with_inconsistent_income"], "conclusion": "less_stable_employment"},
        {"conditions": ["unemployed"], "conclusion": "very_high_risk_income"},
        {"conditions": ["good_credit_score"], "conclusion": "credit_ok"},
        {"conditions": ["fair_credit_score"], "conclusion": "moderate_risk_credit"},
        {"conditions": ["poor_credit_score"], "conclusion": "high_risk_credit"},
        {"conditions": ["no_credit_history"], "conclusion": "moderate_risk_credit"},
        {"conditions": ["has_recent_delinquencies"], "conclusion": "high_risk_credit"},
        {"conditions": ["has_bankruptcy"], "conclusion": "very_high_risk_credit"},
        {"conditions": ["dti_below_30_percent"], "conclusion": "dti_ok"},
        {"conditions": ["dti_between_30_and_43_percent"], "conclusion": "moderate_risk_dti"},
        {"conditions": ["dti_above_43_percent"], "conclusion": "high_risk_dti"},
        {"conditions": ["ltv_below_80_percent"], "conclusion": "ltv_ok"},
        {"conditions": ["ltv_between_80_and_95_percent"], "conclusion": "moderate_risk_ltv"},
        {"conditions": ["ltv_above_95_percent"], "conclusion": "high_risk_ltv"},
        {"conditions": ["has_sufficient_down_payment"], "conclusion": "down_payment_ok"},
        {"conditions": ["insufficient_down_payment"], "conclusion": "high_risk_down_payment"},
        {"conditions": ["has_cash_reserves"], "conclusion": "reserves_ok"},
        {"conditions": ["no_cash_reserves"], "conclusion": "high_risk_reserves"},
        {"conditions": ["income_ok", "credit_ok", "dti_ok", "ltv_ok", "down_payment_ok"], "conclusion": "eligible"},
        {"conditions": ["very_high_risk_income"], "conclusion": "not_eligible"},
        {"conditions": ["very_high_risk_credit"], "conclusion": "not_eligible"},
        {"conditions": ["high_risk_dti", "high_risk_ltv"], "conclusion": "not_eligible"},
        {"conditions": ["high_risk_down_payment", "high_risk_reserves"], "conclusion": "not_eligible"},
        {"conditions": ["moderate_risk_credit", "moderate_risk_dti"], "conclusion": "requires_further_review"},
        {"conditions": ["income_ok", "credit_ok", "moderate_risk_dti"], "conclusion": "eligible_with_conditions"},
    ]
    inferred_facts = set(facts)
    new_fact_added = True
    while new_fact_added:
        new_fact_added = False
        for rule in rules:
            if all(condition in inferred_facts for condition in rule["conditions"]) and rule["conclusion"] not in inferred_facts:
                inferred_facts.add(rule["conclusion"])
                new_fact_added = True
    return inferred_facts

# Visualization
def create_financial_snapshot(dti, ltv):
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = ['Your DTI Ratio (%)', 'Max Recommended DTI (%)', 'Your LTV Ratio (%)', 'Max Recommended LTV (%)']
    values = [dti, 43, ltv, 95]
    colors = ['#4A90E2', '#D0021B', '#4A90E2', '#D0021B']
    bars = ax.bar(labels, values, color=colors)
    ax.set_ylabel('Percentage (%)')
    ax.set_title('Applicant Financial Snapshot', fontsize=16)
    ax.set_ylim(0, max(values) * 1.15)
    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2.0, yval, f'{yval:.1f}%', va='bottom', ha='center', fontweight='bold')
    return fig

# --- Streamlit User Interface ---

# Initialize the RAG knowledge base
knowledge_base = setup_rag_retriever()

st.set_page_config(layout="wide")
st.title("💡 Intelligent System for Loan Application Eligibility")
st.markdown("This system uses a rule-based expert system and a local knowledge base (`corpus.txt`) to evaluate loan eligibility and provide detailed explanations.")

# Input form layout
with st.form(key="loan_application_form"):
    st.subheader("Applicant & Financial Information")
    col1, col2 = st.columns(2)

    with col1:
        income = st.number_input("Annual Income ($)", min_value=0, value=75000, step=1000)
        employment_years = st.slider("Years of Employment", min_value=0, max_value=40, value=5)
        credit_score = st.slider("Credit Score", min_value=300, max_value=850, value=720)
        loan_amount = st.number_input("Loan Amount Requested ($)", min_value=0, value=250000, step=1000)
        down_payment = st.number_input("Down Payment Amount ($)", min_value=0, value=50000, step=1000)

    with col2:
        monthly_debt = st.number_input("Total Monthly Debt Payments ($)", min_value=0, value=1500, step=100)
        property_value = st.number_input("Property Value ($)", min_value=0, value=300000, step=1000)
        cash_reserves = st.number_input("Cash Reserves ($)", min_value=0, value=20000, step=1000)
        is_self_employed = st.checkbox("Self-Employed")
        has_delinquencies = st.checkbox("Has Recent Delinquencies")
        has_bankruptcy = st.checkbox("Has History of Bankruptcy")

    submit_button = st.form_submit_button(label="Evaluate Eligibility")

# --- Evaluation and Output Logic ---
if submit_button:
    # 1. Convert user data to initial facts
    facts = []
    if income >= 50000: facts.append("sufficient_income")
    else: facts.append("insufficient_income")
    if employment_years >= 2: facts.append("employed_for_2_plus_years")
    else: facts.append("employed_for_less_than_2_years")
    if is_self_employed: facts.append("self_employed_with_consistent_income")
    if credit_score >= 740: facts.append("good_credit_score")
    elif 670 <= credit_score < 740: facts.append("fair_credit_score")
    else: facts.append("poor_credit_score")
    if has_delinquencies: facts.append("has_recent_delinquencies")
    if has_bankruptcy: facts.append("has_bankruptcy")
    dti = (monthly_debt / (income / 12)) * 100 if income > 0 else 100
    if dti < 30: facts.append("dti_below_30_percent")
    elif 30 <= dti <= 43: facts.append("dti_between_30_and_43_percent")
    else: facts.append("dti_above_43_percent")
    ltv = (loan_amount / property_value) * 100 if property_value > 0 else 100
    if ltv < 80: facts.append("ltv_below_80_percent")
    elif 80 <= ltv <= 95: facts.append("ltv_between_80_and_95_percent")
    else: facts.append("ltv_above_95_percent")
    if down_payment >= property_value * 0.2: facts.append("has_sufficient_down_payment")
    else: facts.append("insufficient_down_payment")
    if cash_reserves > loan_amount * 0.05: facts.append("has_cash_reserves")
    else: facts.append("no_cash_reserves")

    # 2. Run the expert system
    inferred_facts = forward_chaining(facts)

    # 3. Determine final eligibility
    if "not_eligible" in inferred_facts: eligibility_status = "Not Eligible"
    elif "eligible" in inferred_facts: eligibility_status = "Eligible"
    elif "requires_further_review" in inferred_facts: eligibility_status = "Requires Further Review"
    else: eligibility_status = "Not Eligible" # This default is a safeguard

    # --- Display the Results ---
    st.header("Recommendation & Summary")
    
    # 4. Get RAG summary and chart
    summary = retrieve_and_summarize(inferred_facts, eligibility_status)
    chart = create_financial_snapshot(dti, ltv)

    if eligibility_status == "Eligible":
        st.success(f"**Loan Eligibility Status: {eligibility_status}**")
    elif eligibility_status == "Not Eligible":
        st.error(f"**Loan Eligibility Status: {eligibility_status}**")
    else:
        st.warning(f"**Loan Eligibility Status: {eligibility_status}**")

    res_col1, res_col2 = st.columns([1, 1])
    with res_col1:
        st.subheader("Retrieved Summary from Corpus")
        st.info(summary)
    with res_col2:
        st.subheader("Financial Snapshot")
        st.pyplot(chart)