import os
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from xgboost import XGBClassifier

from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from data_preprocessing import load_data, clean_data, split_features_targets, fit_save_pipeline
import config
from utils import get_logger

logger = get_logger(__name__)

def train_best_classifier(X_train, y_train, X_test, y_test):
    """Train multiple classifiers and select best based on ROC-AUC"""
    models = {
        'Logistic Regression': LogisticRegression(),
        'Random Forest Classifier': RandomForestClassifier(n_estimators=100, random_state=config.RANDOM_STATE),
        'XGBoost Classifier': XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=config.RANDOM_STATE)
    }
    
    best_model = None
    best_score = -1
    best_name = ""
    
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        preds_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else preds
        
        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds)
        rec = recall_score(y_test, preds)
        try:
            auc = roc_auc_score(y_test, preds_proba)
        except:
            auc = 0
            
        logger.info(f"{name} -> Acc: {acc:.4f}, Prec: {prec:.4f}, Rec: {rec:.4f}, AUC: {auc:.4f}")
        
        if auc > best_score:
            best_score = auc
            best_model = model
            best_name = name
            
    logger.info(f"Selected Classifier: {best_name}")
    return best_model

def train_best_regressor(X_train, y_train, X_test, y_test, target_name):
    """Train Regressors and select the best based on R2 Score"""
    models = {
        'Linear Regression': LinearRegression(),
        'Random Forest Regressor': RandomForestRegressor(n_estimators=100, random_state=config.RANDOM_STATE)
    }
    
    best_model = None
    best_score = -float('inf')
    best_name = ""
    
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        mae = mean_absolute_error(y_test, preds)
        r2 = r2_score(y_test, preds)
        
        logger.info(f"{target_name} ({name}) -> RMSE: {rmse:.2f}, MAE: {mae:.2f}, R2: {r2:.4f}")
        
        if r2 > best_score:
            best_score = r2
            best_model = model
            best_name = name
            
    logger.info(f"Selected Regressor for {target_name}: {best_name}")
    return best_model

def main():
    logger.info("Starting Model Training Pipeline...")
    
    # 1. Load Data
    try:
        df = load_data(config.PROCESSED_DATA_PATH)
    except FileNotFoundError:
        logger.error(f"Cannot find {config.PROCESSED_DATA_PATH}. Run generate_data.py first.")
        return
        
    df = clean_data(df)
    
    # 2. Split Features and Targets
    features_raw, targets = split_features_targets(df)
    
    # 3. Form Train-Test Split (we use raw features and then fit the pipeline)
    X_train_raw, X_test_raw, y_train_elig, y_test_elig = train_test_split(
        features_raw, targets['eligibility'], test_size=0.2, random_state=config.RANDOM_STATE
    )
    
    # Ensure targets are aligned for regression
    idx_train = X_train_raw.index
    idx_test = X_test_raw.index
    
    # 4. Pipeline preprocessing
    pipeline = fit_save_pipeline(X_train_raw, config.PIPELINE_PATH)
    X_train_processed = pipeline.transform(X_train_raw)
    X_test_processed = pipeline.transform(X_test_raw)
    
    # 5. Train Classification
    logger.info("--- Training Eligibility Classifier ---")
    classifier_model = train_best_classifier(X_train_processed, y_train_elig, X_test_processed, y_test_elig)
    joblib.dump(classifier_model, config.CLASSIFIER_PATH)
    
    # 6. Train Regression
    logger.info("--- Training Loan Amount Regressor ---")
    y_train_amt = targets['loan_amount'].loc[idx_train]
    y_test_amt = targets['loan_amount'].loc[idx_test]
    amount_model = train_best_regressor(X_train_processed, y_train_amt, X_test_processed, y_test_amt, 'Loan Amount')
    joblib.dump(amount_model, config.LOAN_AMOUNT_MODEL_PATH)
    
    logger.info("--- Training Interest Rate Regressor ---")
    y_train_int = targets['interest_rate'].loc[idx_train]
    y_test_int = targets['interest_rate'].loc[idx_test]
    interest_model = train_best_regressor(X_train_processed, y_train_int, X_test_processed, y_test_int, 'Interest Rate')
    joblib.dump(interest_model, config.INTEREST_MODEL_PATH)
    
    logger.info("--- Training Tenure Regressor ---")
    y_train_ten = targets['tenure'].loc[idx_train]
    y_test_ten = targets['tenure'].loc[idx_test]
    tenure_model = train_best_regressor(X_train_processed, y_train_ten, X_test_processed, y_test_ten, 'Tenure')
    joblib.dump(tenure_model, config.TENURE_MODEL_PATH)

    logger.info("Models saved successfully in models/ directory.")

if __name__ == "__main__":
    main()
