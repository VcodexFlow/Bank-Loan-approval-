import logging

def format_currency(amount):
    """Format numeric amount into INR currency format"""
    # Quick and simple Indian currency formatting for Streamlit presentation
    s = "{:,.2f}".format(amount)
    parts = s.split('.')
    integer_part = parts[0]
    decimal_part = parts[1]
    
    # Custom grouping for Indian numbering system
    if len(integer_part) > 3:
        last_three = integer_part[-3:]
        other = integer_part[:-3]
        other = other.replace(',', '')
        other_formatted = ""
        for i, digit in enumerate(reversed(other)):
            if i > 0 and i % 2 == 0:
                other_formatted = "," + other_formatted
            other_formatted = digit + other_formatted
        integer_part = other_formatted + "," + last_three
        
    return f"₹{integer_part}.{decimal_part}"

def risk_level_calculation(credit_score, income, previous_loan):
    """
    Rule-based risk calculation to align with hybrid ML approach.
    Returns: Risk Level (Low/Medium/High)
    """
    risk_score = 0
    if credit_score < 600:
        risk_score += 3
    elif credit_score < 700:
        risk_score += 1
        
    if income < 500000:
        risk_score += 2
    elif income < 1000000:
        risk_score += 1
        
    if previous_loan == 1:
        risk_score += 1

    if risk_score <= 1:
        return "Low"
    elif risk_score <= 3:
        return "Medium"
    else:
        return "High"

def compute_rule_based_interest_and_tenure(risk_level, income):
    """
    Computes interest rate based on risk level, and tenure based on income.
    Returns: (interest_rate, tenure_months)
    """
    # Interest Rate
    if risk_level == "Low":
        interest_rate = 8.5
    elif risk_level == "Medium":
        interest_rate = 12.0
    else:
        interest_rate = 16.5
        
    # Tenure
    # High income -> shorter tenure (e.g. they can pay faster)
    if income > 1500000:
        tenure_months = 36 # 3 years
    elif income > 800000:
        tenure_months = 60 # 5 years
    else:
        tenure_months = 120 # 10 years
        
    return interest_rate, tenure_months

def get_logger(name):
    """Setup basic logging"""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        # Create console handler
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    return logger
