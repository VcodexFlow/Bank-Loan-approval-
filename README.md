# Bank Loan Application System

A production-quality Machine Learning-powered Bank Loan Application System.

## Features
- **Classification:** Predicts Loan Eligibility (Eligible / Not Eligible)
- **Regression:** Estimates Loan Amount
- **Rule-based Logic:** Calculates risk and assigns an appropriate Interest Rate and Tenure.
- **Explainability:** SHAP feature importance embedded into the Streamlit interface.

## Prerequisites
- Python 3.9+
- See `requirements.txt` for python packages.

## Getting Started

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Data Preparation:**
   We provide a script to generate sophisticated synthetic tabular data for training.
   ```bash
   python generate_data.py
   ```
   *(Note: For real world use, place the Kaggle loan prediction dataset inside `data/raw/` and modify `generate_data.py` to union or process it.)*

3. **Train Models:**
   Trains multiple classifiers and regressors, picking the best performing model.
   ```bash
   python model_training.py
   ```

4. **Run the Application:**
   Starts the Streamlit UI.
   ```bash
   streamlit run app.py
   ```
