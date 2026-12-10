import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from utils import load_split, make_preprocessor


# Adjustable hyperparameters and fixed seed for reproducability
SEED = 42
MODEL_DEPTH = 2         # number of hidden layers
MODEL_WIDTH = 32        # neurons per hidden layer
EPOCHS = 30             # full passes over the training data
BATCH_SIZE = 128
LEARNING_RATE = 0.001


# Helper functions

def to_dense(a):
    """Convert a sparse matrix to a dense array; pass dense arrays through."""
    return a.toarray() if hasattr(a, "toarray") else a

def t(X, y):
    """Convert features and labels to float32 tensors.

    X becomes shape (N, num_features). y becomes shape (N, 1) so it matches
    the model's single-logit output when computing BCEWithLogitsLoss.
    """
    return (torch.tensor(to_dense(X), dtype=torch.float32),
            torch.tensor(y.values, dtype=torch.float32).unsqueeze(1))


def prepare_tensors():
    """Load the shared split, build a validation set, and preprocess.

    Returns (train, val, test), each a tuple of (features, labels) tensors.
    The preprocessor (one-hot encoding + scaling) is fit on the training
    portion only, so no information leaks from validation or test data.
    """
    X_train, X_test, y_train, y_test = load_split()

    # Validation slice carved from TRAIN only; test stays untouched
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=SEED, stratify=y_train)

    prep = make_preprocessor(X_tr)
    X_tr = prep.fit_transform(X_tr)      # fit on train only
    X_val = prep.transform(X_val)
    X_te = prep.transform(X_test)

    return t(X_tr, y_tr), t(X_val, y_val), t(X_te, y_test)


class MLP(nn.Module):
    """Feed-forward network: [Linear -> ReLU] x depth, then a Linear output.

    Outputs a single raw logit per sample (no sigmoid). BCEWithLogitsLoss
    applies the sigmoid internally during training; predict() applies it
    manually at inference time.
    """
    def __init__(self, input_dim, width, depth, output_dim=1):
        super().__init__()
        layers = []
        in_features = input_dim

        # Each hidden block is a Linear layer followed by a ReLU nonlinearity
        for _ in range (depth):
            layers.append(nn.Linear(in_features, width))
            layers.append(nn.ReLU())
            in_features = width

        # Final layer maps to the logit (no activation)    
        layers.append(nn.Linear(in_features, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)      # raw logits, shape (N, 1)

def train_model(model, train, val, num_epochs, batch_size, lr=LEARNING_RATE):
    """Train the model and return per-epoch training and validation loss.

    Uses Adam with binary cross-entropy. Training data is reshuffled every
    epoch. Validation loss is computed on the full validation set after each
    epoch (no gradient updates) so overfitting can be spotted in a plot.
    """
    X_train, y_train = train
    X_val, y_val = val

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loader = DataLoader(TensorDataset(X_train, y_train),
                        batch_size=batch_size, shuffle=True)

    train_hist, val_hist = [], []
    for epoch in range(num_epochs):
        # Training pass: forward, loss, backward, update
        model.train()
        total = 0.0
        for X_b, y_b in loader:
            logits = model(X_b)
            loss = criterion(logits, y_b)
            total += loss.item() * X_b.shape[0]   # weight by batch size

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        train_hist.append(total / X_train.shape[0])   # average loss per sample

        # Validation pass: no gradients, no weight updates
        model.eval()
        with torch.no_grad():
            val_hist.append(criterion(model(X_val), y_val).item())

    return train_hist, val_hist


def predict(model, X, threshold=0.5):
    """Return (hard 0/1 predictions, default probabilities) for X.

    Probabilities come from applying a sigmoid to the logits. Predictions
    are 1 when the probability meets the threshold.
    """
    model.eval()
    with torch.no_grad():
        prob = torch.sigmoid(model(X)).squeeze(1).numpy()
    return (prob >= threshold).astype(int), prob


def run_mlp():
    """Train and evaluate the MLP end to end.

    Returns (y_test, y_pred, y_prob, (model, train_hist, val_hist)), matching
    the return layout of run_knn() and run_random_forest() so all models can
    be compared the same way.
    """
    torch.manual_seed(SEED)   # controls weight init and batch shuffling
    np.random.seed(SEED)

    train, val, test = prepare_tensors()
    model = MLP(train[0].shape[1], MODEL_WIDTH, MODEL_DEPTH)

    train_hist, val_hist = train_model(model, train, val, EPOCHS, BATCH_SIZE)

    X_te, y_te = test
    y_pred, y_prob = predict(model, X_te)
    y_test = y_te.squeeze(1).numpy().astype(int)
    return y_test, y_pred, y_prob, (model, train_hist, val_hist)


if __name__ == "__main__":
    y_test, y_pred, y_prob, (model, tr, va) = run_mlp()
    print("=== MLP ===")
    print(classification_report(y_test, y_pred))
    print("Test AUC:", roc_auc_score(y_test, y_prob))   
