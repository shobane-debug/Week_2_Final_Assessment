
import pandas as pd
import numpy as np

# Reproducible dataset
np.random.seed(42)

n = 1000

# Numerical features
age = np.random.randint(21, 66, n)

annual_income = np.random.randint(
    20000, 200001, n
)

employment_years = np.random.randint(
    0, 41, n
)

credit_score = np.random.randint(
    300, 851, n
)

debt_to_income = np.random.uniform(
    0.05, 0.85, n
)

loan_amount = np.random.randint(
    5000, 100001, n
)

loan_term_months = np.random.choice(
    [12, 24, 36, 48, 60], n
)

interest_rate = np.random.uniform(
    5, 20, n
)

existing_loans = np.random.randint(
    0, 5, n
)

# Categorical features
employment_type = np.random.choice(
    ["Salaried", "Self-employed", "Contract"],
    n
)

education_level = np.random.choice(
    ["High School", "Diploma", "Bachelor",
     "Master", "Doctorate"],
    n
)

property_type = np.random.choice(
    ["Own", "Mortgage", "Rent"],
    n
)

loan_date = pd.date_range(
    start="2023-01-01",
    periods=n,
    freq="D"
)

# Create default probability from risk factors
risk = (
    0.015 * (680 - credit_score)
    + 2.0 * debt_to_income
    + 0.8 * (loan_amount / annual_income)
    + 0.5 * (existing_loans >= 3)
    + 0.5 * (employment_type == "Contract")
)

probability = 1 / (1 + np.exp(-(-3 + risk)))

loan_default = np.random.binomial(
    1, probability
)

# Create DataFrame
df = pd.DataFrame({
    "customer_id": range(1, n + 1),
    "age": age,
    "annual_income": annual_income,
    "employment_years": employment_years,
    "credit_score": credit_score,
    "debt_to_income": debt_to_income,
    "loan_amount": loan_amount,
    "loan_term_months": loan_term_months,
    "interest_rate": interest_rate,
    "existing_loans": existing_loans,
    "employment_type": employment_type,
    "education_level": education_level,
    "property_type": property_type,
    "loan_date": loan_date,
    "loan_default": loan_default
})

# Add missing values
for column in [
    "annual_income",
    "employment_years",
    "credit_score",
    "employment_type",
    "education_level"
]:
    df.loc[
        df.sample(frac=0.03, random_state=42).index,
        column
    ] = np.nan

# Save CSV
df.to_csv("data/bank_loan.csv", index=False)

print("Dataset created successfully!")
print("Dataset shape:", df.shape)
print(df.head())
print("\nMissing values:")
print(df.isnull().sum())

print("\nTarget distribution:")
print(df["loan_default"].value_counts())
