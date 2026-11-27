# Credit Card Default Prediction: Comparing Classifiers

## Overview
This project extends my Statistical and Machine Learning class project. That project
predicted whether a customer defaults on their credit card payment next month. A
Random Forest performed best there. For this AI course, I compare it against other
model families, using the same data and the same train/test split for each model.

**Checkpoint 1 status:** Random Forest and KNN are complete. The deep neural net and
convolutional neural net are planned after this checkpoint.

## Dataset
UCI "Default of Credit Card Clients" (Taiwan), 30,000 clients.
- Target: `default_payment_next_month` (1 = default, 0 = no default)
- Features: credit limit, demographics, six months of repayment status (`PAY_0`-`PAY_6`),
  bill amounts, and payment amounts
- Class imbalance: about 22% of clients default

## Project Structure
| File | Purpose |
|---|---|
| `data_cleaning.py` | Cleans raw data and writes `COMP364_Data_Cleaned.csv` |
| `utils.py` | Shared `load_split()` and `make_preprocessor()` used by every model |
| `random_forest.py` | Random Forest classifier |
| `knn.py` | KNN classifier with grid-searched hyperparameters |

## Data Cleaning
- `EDUCATION` values 0, 5 and 6 are grouped into 4 ("others"); `MARRIAGE` value 0 is grouped into 3.
- `SEX`, `EDUCATION`, `MARRIAGE` and the target are treated as categorical.
- Bill and payment amounts are clipped to a minimum of 1 so logs can be taken.
- New features: `Total_BILL_AMT`, `Total_PAY_AMT`, and log versions of both and of `LIMIT_BAL`.

# Next Steps
- Add a deep neural network and a convolutional neural network (1D CNN over the feature vector).
- Compare all models using ROC curves, PR-AUC, log loss and calibration.
- Test whether AUC differences are statistically meaningful, using cross-validation folds.
- Compare training time and interpretability.
