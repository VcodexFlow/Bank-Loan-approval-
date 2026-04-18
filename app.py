import streamlit as st
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
from io import BytesIO
import joblib

# Optional ReportLab for PDF generation
try:
    from reportlab.pdfgen import canvas
    from reportlab.lib.pagesizes import letter
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False

from inference import LoanInference
from utils import format_currency
import config

st.set_page_config(page_title=config.APP_TITLE, layout="wide")

@st.cache_resource
def load_inference_engine():
    return LoanInference()

def generate_pdf_report(result):
    buffer = BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    c.drawString(100, 750, "Bank Loan Application Report")
    c.drawString(100, 730, "-"*50)
    
    c.drawString(100, 700, f"Eligibility: {'Approved' if result['eligibility'] else 'Rejected'}")
    c.drawString(100, 680, f"Risk Level: {result['risk_level']}")
    if result['eligibility']:
        c.drawString(100, 660, f"Recommended Loan Amount: {format_currency(result['loan_amount_predicted'])}")
        c.drawString(100, 640, f"Interest Rate: {result['interest_rate_rule']}%")
        c.drawString(100, 620, f"Tenure: {result['tenure_months_rule']} months")
    
    c.showPage()
    c.save()
    buffer.seek(0)
    return buffer

def main():
    st.title("🏦 Machine Learning Bank Loan Application")
    st.markdown("Enter applicant details to verify eligibility, estimate loan amounts, and get predictions.")
    
    try:
        engine = load_inference_engine()
    except Exception as e:
        st.error(f"Models not found! Please run `python model_training.py` first.\nError: {e}")
        return

    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📝 Applicant details")
        with st.form("loan_form"):
            credit_score = st.slider("Credit Score", min_value=300, max_value=850, value=700)
            age = st.number_input("Age", min_value=18, max_value=100, value=30)
            income = st.number_input("Annual Income (₹)", min_value=100000, value=600000, step=50000)
            
            prev_loan = st.radio("Previous Loan Taken?", ["No", "Yes"])
            prev_loan_val = 1 if prev_loan == "Yes" else 0
            
            submit = st.form_submit_button("Submit Application")
    
    if submit:
        user_input = {
            'credit_score': credit_score,
            'age': age,
            'income': income,
            'previous_loan': prev_loan_val
        }
        
        with st.spinner("Processing Application..."):
            result = engine.predict(user_input)
        
        with col2:
            st.subheader("📊 Decision Results")
            
            if result['eligibility']:
                st.success("### ✅ Status: Approved")
                
                # Metrics
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Risk Level", result['risk_level'])
                m2.metric("Loan Amount", format_currency(result['loan_amount_predicted']))
                m3.metric("Interest Rate", f"{result['interest_rate_rule']:.2f}%")
                m4.metric("Tenure", f"{result['tenure_months_rule']} mos")
                
                # ML Comparisons expander
                with st.expander("Show ML vs Rule-based Comparisons"):
                    st.write(f"**ML Interest Prediction:** {result['ml_comparisons']['interest_rate_ml']:.2f}%")
                    st.write(f"**ML Tenure Prediction:** {result['ml_comparisons']['tenure_months_ml']} months")
            else:
                st.error("### ❌ Status: Rejected")
                st.write("Unfortunately, the applicant does not meet the eligibility criteria.")
                st.write(f"**Risk Level:** {result['risk_level']}")
            
            if REPORTLAB_AVAILABLE:
                pdf_bytes = generate_pdf_report(result)
                st.download_button(
                    label="Download Loan Report (PDF)",
                    data=pdf_bytes,
                    file_name="loan_decision_report.pdf",
                    mime="application/pdf"
                )
        
        st.divider()
        st.subheader("🧠 Explainability Area")
        
        try:
            model = engine.classifier
            X_proc = result['processed_features']
            
            try:
                # Basic handling if model is tree based
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X_proc)
                
                st.write("### SHAP Waterfall feature contribution")
                fig, ax = plt.subplots(figsize=(6, 4))
                
                # Based on the model type, shap_values might be a list or a single array
                if isinstance(shap_values, list):
                    shap.waterfall_plot(shap.Explanation(values=shap_values[1][0], 
                                                         base_values=explainer.expected_value[1], 
                                                         data=X_proc[0]), show=False)
                else:
                    shap.waterfall_plot(shap.Explanation(values=shap_values[0], 
                                                         base_values=explainer.expected_value, 
                                                         data=X_proc[0]), show=False)
                
                st.pyplot(fig)
            except Exception as e:
                # If linear model or XGB is failing with TreeExplainer, fallback to default SHAP or just Feature importances
                st.warning("Could not generate SHAP waterfall. Falling back to global metric importances.")
                try:
                    if hasattr(model, 'feature_importances_'):
                        fig, ax = plt.subplots()
                        ax.barh(np.arange(X_proc.shape[1]), model.feature_importances_, align='center')
                        ax.set_yticks(np.arange(X_proc.shape[1]))
                        st.write("### Feature Importances")
                        st.pyplot(fig)
                    elif hasattr(model, 'coef_'):
                        fig, ax = plt.subplots()
                        ax.barh(np.arange(X_proc.shape[1]), model.coef_[0], align='center')
                        ax.set_yticks(np.arange(X_proc.shape[1]))
                        st.write("### Feature Coefficients")
                        st.pyplot(fig)
                except Exception as inner_e:
                    st.error(f"Fallback plot also failed: {inner_e}")
                
        except Exception as e:
            st.warning(f"Could not load explainability modules: {e}")

if __name__ == "__main__":
    main()
