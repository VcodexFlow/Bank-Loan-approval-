import joblib
import pandas as pd
import config
from utils import risk_level_calculation, compute_rule_based_interest_and_tenure, get_logger

logger = get_logger(__name__)

class LoanInference:
    def __init__(self):
        try:
            self.pipeline = joblib.load(config.PIPELINE_PATH)
            self.classifier = joblib.load(config.CLASSIFIER_PATH)
            self.amount_model = joblib.load(config.LOAN_AMOUNT_MODEL_PATH)
            # We also load the regressors if we want to ensemble or just compare
            # with rule-based approach, but we'll use ML for amount, and rule-based for rate/tenure as requested
            self.interest_model = joblib.load(config.INTEREST_MODEL_PATH)
            self.tenure_model = joblib.load(config.TENURE_MODEL_PATH)
        except Exception as e:
            logger.error(f"Error loading models: {e}")
            raise e

    def predict(self, user_input_dict):
        """
        user_input_dict: {
            'credit_score': int,
            'age': int,
            'income': float,
            'previous_loan': int (0/1)
        }
        """
        # 1. Convert input -> DataFrame
        df = pd.DataFrame([user_input_dict])
        
        # 2. Apply preprocessing pipeline
        X_processed = self.pipeline.transform(df)
        
        # 3. Predict Eligibility (ML)
        eligibility = self.classifier.predict(X_processed)[0]
        
        # 4. Predict Amount (ML)
        amount_ml = self.amount_model.predict(X_processed)[0]
        
        # Calculate Risk Level
        risk_level = risk_level_calculation(
            user_input_dict['credit_score'], 
            user_input_dict['income'], 
            user_input_dict['previous_loan']
        )
        
        # 5. Hybrid Rule-based predictions for interest and tenure
        # As per the requirements: "ML -> eligibility + amount, Rule-based -> interest + tenure"
        interest_rate, tenure_months = compute_rule_based_interest_and_tenure(risk_level, user_input_dict['income'])
        
        # (Optional) Evaluate what ML would have said
        interest_ml = self.interest_model.predict(X_processed)[0]
        tenure_ml = self.tenure_model.predict(X_processed)[0]
        
        response = {
            'eligibility': bool(eligibility),
            'risk_level': risk_level,
            'loan_amount_predicted': float(amount_ml) if eligibility else 0.0,
            'interest_rate_rule': float(interest_rate),
            'tenure_months_rule': int(tenure_months),
            'ml_comparisons': {
                'interest_rate_ml': float(interest_ml),
                'tenure_months_ml': int(tenure_ml)
            },
            'processed_features': X_processed,
            'raw_df': df
        }
        
        return response
