"""Random Forest baseline (best model from the original project).

Fits a 200-tree RandomForestClassifier on all predictors. Trees need no
scaling, so the features are used as-is. run_random_forest() returns
(y_test, y_pred, y_prob, fitted_model), the same layout as the other models.
Running this file directly prints a classification report and test AUC.
"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from utils import load_split

def run_random_forest():
    # Load train/test split for RF model
    X_train, X_test, y_train, y_test = load_split()

    # Create model and fit
    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    rf.fit(X_train, y_train)

    # Final prediction probabilities
    y_pred = rf.predict(X_test)
    y_prob = rf.predict_proba(X_test)[:, 1]

    return y_test, y_pred, y_prob, rf


if __name__ == "__main__":
    y_test, y_pred, y_prob, rf = run_random_forest()
    print("=== Random Forest (All Predictors) ===")
    print(classification_report(y_test, y_pred))
    print("AUC:", roc_auc_score(y_test, y_prob))
