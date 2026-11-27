from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import classification_report, roc_auc_score
from utils import load_split, make_preprocessor


def run_knn():
    # Train/Test split for KNN
    X_train, X_test, y_train, y_test = load_split()

    # Chain preprocessing and KNN into one pipeline so the one-hot encoding and scaling are re-fit on only the training portion
    pipe = Pipeline([
        ("prep", make_preprocessor(X_train)),
        ("knn", KNeighborsClassifier()),
    ])

    # Number of neighbors (k) and whether all neighbors vote equally or closer neighbors count more
    param_grid = {
        "knn__n_neighbors": [15, 30, 50, 75, 100],
        "knn__weights": ["uniform", "distance"],
    }

    # 5-fold stratified cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    search = GridSearchCV(pipe, param_grid, scoring="roc_auc", cv=cv, n_jobs=-1)
    search.fit(X_train, y_train)

    # Fit the best parameters found and score untouched test set
    best = search.best_estimator_
    y_pred = best.predict(X_test)
    y_prob = best.predict_proba(X_test)[:, 1]

    return y_test, y_pred, y_prob, search


if __name__ == "__main__":
    y_test, y_pred, y_prob, search = run_knn()
    print("=== KNN ===")
    print("Best params:", search.best_params_)
    print("CV AUC:", search.best_score_)
    print(classification_report(y_test, y_pred))
    print("Test AUC:", roc_auc_score(y_test, y_prob))
