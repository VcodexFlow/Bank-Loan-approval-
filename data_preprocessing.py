import pandas as pd
import numpy as np
import joblib
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.base import BaseEstimator, TransformerMixin
import config

class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Custom transformer to add engineered features."""
    def fit(self, X, y=None):
        return self
        
    def transform(self, X):
        X_copy = X.copy()
        
        # Ensure we are working with correct columns
        # income_to_loan_ratio logically helps, but user just inputs income during inference.
        # So we can calculate `income_to_age_ratio` or other generic features.
        if 'income' in X_copy.columns and 'age' in X_copy.columns:
            X_copy['income_to_age_ratio'] = X_copy['income'] / X_copy['age']
            
        return X_copy

def load_data(path):
    """Load dataframe from csv"""
    return pd.read_csv(path)

def clean_data(df):
    """Handles missing values and drops irrelevant columns if any"""
    df_cleaned = df.dropna().copy()
    return df_cleaned

def get_preprocessing_pipeline():
    """
    Creates and returns the sklearn ColumnTransformer pipeline 
    combining standard scaling and feature engineering.
    """
    # Define features to scale and encode
    numeric_features = ['credit_score', 'age', 'income']
    # 'previous_loan' is 0/1, sometimes categorical, we can leave it as passthrough or one-hot encode
    categorical_features = ['previous_loan']

    # We will build a pipeline where we first do feature engineering then scale
    # Since FeatureEngineer adds 'income_to_age_ratio' (numeric), let's include it
    
    numeric_transformer = Pipeline(steps=[
        ('scaler', StandardScaler())
    ])

    # No real transformation for 0/1 int type, but let's keep it robust
    categorical_transformer = Pipeline(steps=[
        ('passthrough', 'passthrough')
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features + ['income_to_age_ratio']),
            ('cat', categorical_transformer, categorical_features)
        ],
        remainder='drop' # Drop other columns not specified (like targets)
    )

    full_pipeline = Pipeline(steps=[
        ('feature_engineer', FeatureEngineer()),
        ('preprocessor', preprocessor)
    ])
    
    return full_pipeline

def split_features_targets(df):
    """Splits dataframe into features and individual targets."""
    features = df[['credit_score', 'age', 'income', 'previous_loan']]
    
    # Targets
    target_eligibility = df['eligibility']
    target_amount = df['loan_amount']
    # Removing these targets because we might do rule based purely, but model training still demands that we train it
    target_interest = df.get('interest_rate', pd.Series())
    target_tenure = df.get('tenure', pd.Series())
    
    targets = {
        'eligibility': target_eligibility,
        'loan_amount': target_amount,
        'interest_rate': target_interest,
        'tenure': target_tenure
    }
    
    return features, targets

def fit_save_pipeline(features, file_path=config.PIPELINE_PATH):
    """Fits the preprocessing pipeline on training data and saves it."""
    pipeline = get_preprocessing_pipeline()
    pipeline.fit(features)
    joblib.dump(pipeline, file_path)
    return pipeline
