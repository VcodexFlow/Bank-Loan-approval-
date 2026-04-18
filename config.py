import os

# Base Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DATA_PATH = os.path.join(DATA_DIR, "raw", "loan_application_data.csv")
PROCESSED_DATA_PATH = os.path.join(DATA_DIR, "processed", "synthetic_data.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Model Paths
CLASSIFIER_PATH = os.path.join(MODELS_DIR, "classifier.pkl")
LOAN_AMOUNT_MODEL_PATH = os.path.join(MODELS_DIR, "loan_amount_model.pkl")
INTEREST_MODEL_PATH = os.path.join(MODELS_DIR, "interest_model.pkl")
TENURE_MODEL_PATH = os.path.join(MODELS_DIR, "tenure_model.pkl")
PIPELINE_PATH = os.path.join(MODELS_DIR, "preprocessing_pipeline.pkl")

# Data Generation Params
SYNTHETIC_DATA_SIZE = 5000
RANDOM_STATE = 42

# UI Constants
APP_TITLE = "Bank Loan Application System"
