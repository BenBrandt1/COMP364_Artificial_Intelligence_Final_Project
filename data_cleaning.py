"""Clean the raw UCI credit card default data.

Folds undocumented EDUCATION codes (0, 5, 6) into 4 ("other") and MARRIAGE
code 0 into 3 ("other"), clips bill and payment amounts to >= 1, and adds
engineered features: total billed, total paid, and the logs of total
billed, total paid, and credit limit.
"""

import pandas as pd
import numpy as np

# Path to the raw CSV file
credit_df = pd.read_csv("data/COMP364_Data.csv")

#EDUCATION: valid values are {1, 2, 3, 4}, others replaced with 4 ("others")
credit_df["EDUCATION"] = credit_df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})

# MARRIAGE: valid values are {1, 2, 3}, replace 0 with 3 ("others")
credit_df["MARRIAGE"] = credit_df["MARRIAGE"].replace({0: 3})

# Ensure categorical columns are set properly
categorical_cols = ["SEX", "EDUCATION", "MARRIAGE", "default_payment_next_month"]
credit_df[categorical_cols] = credit_df[categorical_cols].astype("category")

# Ensure evenly distributed variables by taking the log of Bills and Pay columns
# Creating new sum columns for BILL_AMT and PAY_AMT
bill_cols = ['BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3', 'BILL_AMT4', 'BILL_AMT5', 
'BILL_AMT6']
pay_amt_cols = ['PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3', 'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6']
credit_df[bill_cols] = credit_df[bill_cols].clip(lower=1)
credit_df[pay_amt_cols] = credit_df[pay_amt_cols].clip(lower=1)

credit_df['Total_BILL_AMT'] = (credit_df[bill_cols]).sum(axis=1)
credit_df['Total_PAY_AMT'] = (credit_df[pay_amt_cols]).sum(axis=1)

credit_df['log_Total_BILL_AMT']  = np.log(credit_df['Total_BILL_AMT'])
credit_df['log_Total_PAY_AMT'] = np.log(credit_df['Total_PAY_AMT'])
credit_df['log_Limit_BAL'] = np.log(credit_df['LIMIT_BAL'])

credit_df.to_csv("data/COMP364_Data_Cleaned.csv", index=False)








