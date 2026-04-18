import pandas as pd
import numpy as np
import os
import config

def generate_synthetic_data(num_samples=5000):
    np.random.seed(config.RANDOM_STATE)
    
    # Generate features
    # credit_score: 300 - 850
    credit_scores = np.random.randint(300, 851, size=num_samples)
    
    # age: 21 - 65
    ages = np.random.randint(21, 66, size=num_samples)
    
    # income: 2L to 30L (using a log-normal distribution for realism, clipped)
    incomes = np.random.lognormal(mean=14, sigma=0.8, size=num_samples)
    incomes = np.clip(incomes, 200000, 3000000).astype(int)
    
    # previous_loan: 0 or 1
    previous_loans = np.random.choice([0, 1], size=num_samples, p=[0.7, 0.3])
    
    df = pd.DataFrame({
        'credit_score': credit_scores,
        'age': ages,
        'income': incomes,
        'previous_loan': previous_loans
    })
    
    # Generate targets with financial logic
    # Eligibility: CS > 700 and income > 500000 -> 1, but let's add some noise
    # (some 650 with high income get it, some 700 with low income don't)
    base_eligibility = (df['credit_score'] > 700) & (df['income'] > 500000)
    # Add random noise: flip 5% of labels
    noise_mask = np.random.rand(num_samples) < 0.05
    eligibility = base_eligibility ^ noise_mask
    df['eligibility'] = eligibility.astype(int)
    
    # Loan Amount: income * 0.3 to 0.5 (add some noise)
    multiplier = np.random.uniform(0.3, 0.5, size=num_samples)
    df['loan_amount'] = (df['income'] * multiplier).astype(int)
    # Only assign loan amount if eligible, else 0 (or some fallback value to train on)
    # Actually, for regressors it's good to have target only on approved applications?
    # Let's generate amount for everyone, meaning "potential loan amount"
    
    # Interest Rate: 15 - (credit_score / 100) + noise
    base_interest = 15.0 - (df['credit_score'] / 100.0)
    interest_noise = np.random.normal(0, 0.5, size=num_samples)
    df['interest_rate'] = np.clip(base_interest + interest_noise, 7.0, 18.0)
    
    # Loan Tenure: high income -> shorter, low income -> longer
    # Let's say: 12 months to 120 months based on income
    # Inverse relation with income: (3,000,000 - income) / 3,000,000 * 120 + 12
    # Add noise as well
    base_tenure = ((3000000 - df['income']) / 3000000.0) * 108 + 12
    tenure_noise = np.random.normal(0, 12, size=num_samples)
    df['tenure'] = np.clip(base_tenure + tenure_noise, 12, 120).astype(int)
    
    return df

if __name__ == "__main__":
    print("Generating synthetic data...")
    df = generate_synthetic_data(config.SYNTHETIC_DATA_SIZE)
    
    os.makedirs(os.path.dirname(config.PROCESSED_DATA_PATH), exist_ok=True)
    df.to_csv(config.PROCESSED_DATA_PATH, index=False)
    
    print(f"Generated {config.SYNTHETIC_DATA_SIZE} samples and stored at {config.PROCESSED_DATA_PATH}")
