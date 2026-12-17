# Credit Card Default Prediction: Comparing Classifiers

## Overview
This project extends my Statistical and Machine Learning class project. That project
predicted whether a customer defaults on their credit card payment next month, and a
Random Forest performed best there. For this AI course, I compare the Random Forest
against three other model families (KNN, an MLP, and a hybrid 1D CNN), using the same
data and the same train/test split for every model.

`main.py` runs everything end to end: it trains all four models, builds a metrics table,
saves reports and plots, and rescores the five dummy customers from the original project.

## Dataset
UCI "Default of Credit Card Clients" (Taiwan, 2005), 30,000 clients.
- Target: `default_payment_next_month` (1 = default, 0 = no default)
- Features: credit limit, demographics, six months of repayment status (`PAY_0`-`PAY_6`),
  bill amounts, and payment amounts
- Class imbalance: about 22% of clients default

## Project Structure
| File | Purpose |
|---|---|
| `data_cleaning.py` | Cleans raw data and writes `data/COMP364_Data_Cleaned.csv` |
| `utils.py` | Shared `load_split()` and `make_preprocessor()` used by every model |
| `random_forest.py` | Random Forest classifier (200 trees) |
| `knn.py` | KNN classifier with grid-searched hyperparameters |
| `mlp.py` | PyTorch multi-layer perceptron |
| `cnn.py` | PyTorch hybrid 1D CNN (time series + static features) |
| `customers.py` | Builds the five dummy customers and scores them with every model |
| `viz.py` | Plotting functions for all figures |
| `main.py` | Runs all models, builds the metrics table, saves reports and plots |

Each model file exposes a `run_*()` function that returns
`(y_test, y_pred, y_prob, artifacts)`, so all models can be evaluated the same way.
For Random Forest the artifact is the fitted model, for KNN it is the fitted
`GridSearchCV` (which wraps the full preprocessing pipeline), and for the MLP and CNN it
is a dictionary containing the trained model, the fitted preprocessors, and the
train/validation loss histories. The MLP and CNN modules also provide `predict_new()`
for scoring raw customer rows.

## Data Cleaning
- `EDUCATION` values 0, 5 and 6 are grouped into 4 ("others"); `MARRIAGE` value 0 is grouped into 3.
- `SEX`, `EDUCATION`, `MARRIAGE` and the target are treated as categorical.
- Bill and payment amounts are clipped to a minimum of 1 so logs can be taken.
- New features: `Total_BILL_AMT`, `Total_PAY_AMT`, and log versions of both and of `LIMIT_BAL`.

The models use 28 features: the original 23 plus the five engineered ones above.
`ID` and the target are dropped before training.

## Evaluation Setup
- All models use the same stratified 70/30 train/test split (`random_state=42`) from
  `load_split()`, giving 9,000 test customers. `main.py` checks that every model is scored
  on identical test rows.
- Random Forest is trained on the features as-is (trees need no scaling) and uses
  200 trees with default settings otherwise.
- KNN is tuned with 5-fold stratified cross-validation over `n_neighbors`
  (15, 30, 50, 75, 100) and `weights` (uniform, distance), scored on ROC AUC, then refit on
  the full training set.
- The MLP and CNN hold out 20% of the training data as a validation set (about 56% of all
  data is used for training) to monitor loss each epoch. Preprocessing is fit on the
  training portion only. The test set is used once for final scoring.
- The MLP and CNN use a single fixed hyperparameter configuration and one seed (42);
  they have not been tuned with a search like KNN.
- Predictions use a 0.5 probability threshold. Precision, recall and F1 are reported for
  the default class.
- Run time covers the whole `run_*()` call (loading, preprocessing, and training), so
  KNN's time includes its grid search.

## Models

### Random Forest (`random_forest.py`)
- 200 trees on all predictors, `random_state=42`. This is the baseline carried over from
  the original project, with the extra engineered features from that project removed
  (`Total_PAY` and `PAY_0_x_PAY_2`) so the feature set matches the other models.

### KNN (`knn.py`)
- A scikit-learn `Pipeline` of one-hot encoding plus scaling followed by
  `KNeighborsClassifier`, so preprocessing is re-fit inside each cross-validation fold.

### MLP (`mlp.py`)
- Feed-forward network with 2 hidden layers of 32 units (ReLU), one output logit.
- Binary cross-entropy loss (`BCEWithLogitsLoss`), Adam optimizer, learning rate 0.001,
  30 epochs, batch size 128.
- Inputs: one-hot encoded categoricals plus standardized numeric features (the same
  `make_preprocessor()` used by KNN).

### CNN (`cnn.py`)
- The CNN does not treat the full feature vector as a sequence. Neighboring columns in the
  flat feature vector have no natural order, so a convolution over them would be arbitrary.
- Instead, the six months of history are arranged as a 3-channel time series of shape
  `(3, 6)`: repayment status, log bill amount, and log payment amount, ordered oldest
  to newest month.
- Two `Conv1d` layers (16 filters, kernel size 3, padding 1) process the series.
- The remaining features (demographics, credit limit, engineered totals; 16 features
  after encoding) pass through a separate linear branch.
- The two branches are concatenated and passed through a hidden layer to a single logit.
- Same loss, optimizer, learning rate, epochs and batch size as the MLP.

## Results
Test-set scores from one run of `main.py` (9,000 test customers; precision, recall and F1
are for the default class). Run times depend on the machine.

| Model | Accuracy | Precision | Recall | F1 | AUC | Time (s) |
|---|---|---|---|---|---|---|
| Random Forest | 0.8124 | 0.6330 | 0.3621 | 0.4607 | 0.7586 | 24.7 |
| KNN | 0.8066 | 0.6389 | 0.2888 | 0.3978 | 0.7652 | 20.3 |
| MLP | 0.8169 | 0.6358 | 0.4033 | 0.4935 | 0.7780 | 40.0 |
| CNN | 0.8167 | 0.6521 | 0.3672 | 0.4698 | 0.7738 | 43.0 |

Main observations:
- All four models fall within about 0.02 AUC (0.759 to 0.778). The MLP is highest, but each
  model was run once, so these gaps are too small to declare a clear winner.
- Accuracy (0.81 to 0.82) is only slightly above the roughly 78% obtained by predicting
  "no default" for everyone, so recall and F1 on the default class are more informative.
- At the 0.5 threshold every model misses most defaulters (recall 0.29 to 0.40, so
  60% to 71% of defaulters are classified as non-default), while precision is about 0.63 to 0.65.
- AUC does not depend on the threshold, but recall, precision and F1 do. Lowering the
  threshold would trade precision for recall; the precision-recall curves show the tradeoff.

## Output Files
Running `main.py` writes the following to `output/`:
| File | Contents |
|---|---|
| `metrics_summary.csv` | Metrics table (accuracy, precision, recall, F1, AUC, time) |
| `classification_reports.txt` | Full scikit-learn classification report and AUC per model |
| `roc_curves.png` | ROC curves for all four models |
| `precision_recall.png` | Precision-recall curves, with the default-rate baseline |
| `confusion_matrices.png` | Row-normalized confusion matrix per model |
| `loss_curves.png` | MLP and CNN train and validation loss per epoch |
| `metric_comparison.png` | Grouped bar chart of precision, recall, F1 and AUC |
| `customer_predictions.csv` | Dummy customer default probabilities for each model |
| `customer_predictions.png` | Heatmap of the dummy customer probabilities |

## Dummy Customers
The five dummy customers from the original project are rebuilt in `customers.py` and scored
by all four models. They range from a small-limit, responsible borrower to a heavy spender
who makes almost no payments. The results include the probabilities reported in the
original project for reference. Two things make the comparison with the original
Random Forest approximate:
- The new feature set has no `Total_PAY` or `PAY_0_x_PAY_2`, which the original model used.
- Customers are built from their written descriptions. In the original one-hot encoding,
  three customers' marital status did not match their description (two described as single
  were encoded as married, and one described as married was encoded as single), so those
  customers differ from the original encoding.

## Limitations
- Each model was run once with one split and one seed, so small differences are not
  statistically tested.
- The MLP and CNN hyperparameters were chosen by hand and not searched; KNN was tuned with
  cross-validation and Random Forest was not tuned.
- The MLP and CNN train on about 56% of the data (the validation set is held out), while
  KNN and Random Forest train on the full 70%.
- Results use a fixed 0.5 threshold on an imbalanced dataset (about 22% defaults).

## Next Steps
- Repeat the comparison across multiple seeds and splits, and test whether the AUC
  differences are statistically meaningful (for example with bootstrap confidence intervals).
- Tune the MLP and CNN hyperparameters (and Random Forest) with a random search, and consider
  training the final neural nets on the full 70% training set.
- Evaluate lower decision thresholds and class weighting or oversampling to improve recall on defaulters.
- Compare calibration and interpretability across models.
