# Credit Card Default Prediction: Comparing Classifiers

## Overview
This project extends my Statistical and Machine Learning class project. That project
predicted whether a customer defaults on their credit card payment next month. A
Random Forest performed best there. For this AI course, I compare it against other
model families, using the same data and the same train/test split for each model.

**Checkpoint 1 status:** Random Forest and KNN are complete. The deep neural net and
convolutional neural net are planned after this checkpoint.

**Checkpoint 2 status:** All four models are now implemented: Random Forest, KNN,
MLP (feed-forward neural network), and a hybrid 1D CNN. The MLP and CNN were added in
Checkpoint 2. Final comparison and statistical testing are still to come (see Next Steps).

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
| `mlp.py` | *(Added in Checkpoint 2)* PyTorch multi-layer perceptron |
| `cnn.py` | *(Added in Checkpoint 2)* PyTorch hybrid 1D CNN (time series + static features) |

Each model file exposes a `run_*()` function that returns
`(y_test, y_pred, y_prob, ...)`, so all models can be evaluated the same way.

## Data Cleaning
- `EDUCATION` values 0, 5 and 6 are grouped into 4 ("others"); `MARRIAGE` value 0 is grouped into 3.
- `SEX`, `EDUCATION`, `MARRIAGE` and the target are treated as categorical.
- Bill and payment amounts are clipped to a minimum of 1 so logs can be taken.
- New features: `Total_BILL_AMT`, `Total_PAY_AMT`, and log versions of both and of `LIMIT_BAL`.

## Evaluation Setup
- All models use the same stratified 70/30 train/test split (`random_state=42`) from `load_split()`.
- KNN is tuned with 5-fold stratified cross-validation, scored on ROC AUC, then refit on the full training set.
- *(Checkpoint 2)* The MLP and CNN hold out 20% of the training data as a validation set
  (about 56% of all data is used for training) to monitor loss each epoch. Preprocessing is
  fit on the training portion only. The test set is used once for final scoring.
- *(Checkpoint 2)* Neural nets use a single fixed hyperparameter configuration and one seed (42);
  they have not been tuned with a search like KNN.

## Models Added in Checkpoint 2

### MLP (`mlp.py`)
- Feed-forward network with 2 hidden layers of 32 units (ReLU), one output logit.
- Binary cross-entropy loss (`BCEWithLogitsLoss`), Adam optimizer, learning rate 0.001,
  30 epochs, batch size 128.
- Inputs: one-hot encoded categoricals plus standardized numeric features (the same
  `make_preprocessor()` used by KNN).

### CNN (`cnn.py`)
- The CNN does not treat the full feature vector as a sequence, which was the original plan in Checkpoint 1.
  Neighboring columns in the flat feature vector have no natural order, so a convolution
  over them would be arbitrary.
- Instead, the six months of history are arranged as a 3-channel time series of shape
  `(3, 6)`: repayment status, log bill amount, and log payment amount, ordered oldest
  to newest month.
- Two `Conv1d` layers (16 filters, kernel size 3, padding 1) process the series.
- The remaining features (demographics, credit limit, engineered totals; 16 features
  after encoding) pass through a separate linear branch.
- The two branches are concatenated and passed through a hidden layer to a single logit.
- Same loss, optimizer, learning rate, epochs and batch size as the MLP.

## Next Steps
- Compare all models using ROC curves, PR-AUC, log loss and calibration.
- Test whether AUC differences are statistically meaningful, using cross-validation folds
  or multiple seeds for the neural nets.
- Tune MLP and CNN hyperparameters, and consider training the final neural nets on the full
  70% training set for a fairer comparison with KNN and Random Forest.
- Compare training time and interpretability.
- Use 5 dummy samples to compare results