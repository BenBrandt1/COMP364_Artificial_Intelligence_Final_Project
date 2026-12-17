"""Two-branch 1D convolutional network in PyTorch.

Treats each customer's six months of history (payment status, bill amount,
payment amount) as a 3-channel sequence of length 6 and runs it through Conv1d
layers. Non-temporal features (age, limit, demographics, totals) go through a
separate dense branch. The two branches are concatenated and passed to a
final classifier that outputs one logit. Monthly dollar amounts are
log-transformed, and all scalers and encoders are fit on training data only.
run_cnn() returns (y_test, y_pred, y_prob, dict with the model, preprocessors,
and loss histories). predict_new() scores raw customer rows.
Running this file directly prints a classification report and test AUC.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import classification_report, roc_auc_score
from utils import load_split, CAT

# Adjustable hyperparameters and fixed seed for reproducibility
SEED = 42
NUM_STEPS = 6           # months of history (sequence length)
IN_CHANNELS = 3         # status, bill amount, payment amount
KERNEL_SIZE = 3
STRIDE = 1
PADDING = 1             # keeps sequence length at 6 with kernel 3, stride 1
NUM_CONV_LAYERS = 2
CHANNELS = 16           # filters per conv layer
STATIC_HIDDEN = 16      # width of the non-temporal branch
FC_HIDDEN_DIM = 32      # width of the layer after concatenation
EPOCHS = 30
BATCH_SIZE = 128
LEARNING_RATE = 0.001


# Column groups, ordered oldest month first (index 0 = April, 5 = September).
# The block order (status, then bills, then payments) matters: reshaping the
# 18 columns to (3, 6) relies on each variable's six months being contiguous.
PAY_COLS = ["PAY_6", "PAY_5", "PAY_4", "PAY_3", "PAY_2", "PAY_0"]
BILL_COLS = [f"BILL_AMT{i}" for i in range(6, 0, -1)]
AMT_COLS = [f"PAY_AMT{i}" for i in range(6, 0, -1)]
SERIES_COLS = PAY_COLS + BILL_COLS + AMT_COLS

def log_money(df):
    """Return a copy of df with monthly bills and payments log-transformed.

    Values are clipped to >= 1 first (negative bills / zero payments) so the
    log is defined. This reduces the heavy right skew in dollar amounts.
    """
    df = df.copy()
    df[BILL_COLS + AMT_COLS] = np.log(df[BILL_COLS + AMT_COLS].clip(lower=1))
    return df


def fit_transformers(X_tr):
    """Fit the scalers/encoders on training data only.

    Returns:
        series_scaler: standardizes each of the 18 time-series columns.
        static_prep: one-hot encodes the categorical columns and standardizes
            the remaining numeric columns (everything not in the series).
    """
    series_scaler = StandardScaler().fit(X_tr[SERIES_COLS])
    static_num = [c for c in X_tr.columns if c not in CAT + SERIES_COLS]
    static_prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
        ("num", StandardScaler(), static_num),
    ]).fit(X_tr)
    return series_scaler, static_prep

def series_tensor(df, series_scaler):
    """Scale the 18 series columns and reshape to (N, 3, 6) = (N, channels, months)."""
    scaled = series_scaler.transform(df[SERIES_COLS])
    return torch.tensor(scaled.reshape(-1, IN_CHANNELS, NUM_STEPS), dtype=torch.float32)

def static_tensor(df, static_prep):
    """Encode and scale the non-temporal features into an (N, static_dim) tensor."""
    a = static_prep.transform(df)
    a = a.toarray() if hasattr(a, "toarray") else a     # densify if sparse
    return torch.tensor(a, dtype=torch.float32)

def pack(df, y, series_scaler, static_prep):
    """Bundle one data split as (series tensor, static tensor, label tensor)."""
    return (series_tensor(df, series_scaler),
            static_tensor(df, static_prep),
            torch.tensor(y.values, dtype=torch.float32))

def prepare_tensors():
    """Load the shared split, build a validation set, and preprocess everything.

    Returns (train, val, test), each a (series, static, labels) tuple.
    Transformers are fit on the training portion only to avoid leakage.
    """
    X_train, X_test, y_train, y_test = load_split()
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=SEED, stratify=y_train)

    X_tr, X_val, X_test = log_money(X_tr), log_money(X_val), log_money(X_test)
    series_scaler, static_prep = fit_transformers(X_tr)

    return (pack(X_tr, y_tr, series_scaler, static_prep),
            pack(X_val, y_val, series_scaler, static_prep),
            pack(X_test, y_test, series_scaler, static_prep),
            (series_scaler, static_prep))


class TimeSeriesCNN(nn.Module):
    """Two-branch network:

        series (N, 3, 6) -> [Conv1d -> ReLU] x num_conv_layers -> flatten ----+
                                                                              +-> concat
        static (N, static_dim) -> Linear -> ReLU ----------------------------+
                                                                              |
        concat -> Linear -> ReLU -> Linear(1)  (raw logit)
    """
    def __init__(self, static_dim, in_channels, input_len, channels, kernel_size,
                 stride, padding, num_conv_layers, static_hidden, fc_hidden_dim):

        super().__init__()
        self.in_channels = in_channels
        self.input_len = input_len
        self.channels = channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.num_conv_layers = num_conv_layers

        # Convolutional branch: first layer takes the 3 input channels,
        # later layers take the previous layer's output channels
        blocks = []
        for i in range(num_conv_layers):
            in_ch = in_channels if i == 0 else channels
            blocks.append(nn.Sequential(
                nn.Conv1d(in_ch, channels, kernel_size, stride, padding),
                nn.ReLU()))
            
        self.conv_layers = nn.Sequential(*blocks)

        # Measure the flattened conv output size by pushing a dummy input
        # through, then check it against the hand-calculated formula
        with torch.no_grad():
            self.conv_output_length = self.conv_layers(
                torch.zeros(1, in_channels, input_len)).flatten(1).shape[1]
        assert self.conv_output_length == self.calc_conv_out_len_explicit()

        # Non-temporal branch
        self.static_branch = nn.Sequential(
            nn.Linear(static_dim, static_hidden), nn.ReLU())

        # Fusion: flattened conv features + static features -> hidden -> logit
        self.fc_layer = nn.Sequential(
            nn.Linear(self.conv_output_length + static_hidden, fc_hidden_dim),
            nn.ReLU())
        self.classifier = nn.Linear(fc_hidden_dim, 1)

    def calc_conv_out_len_explicit(self):
        """Compute the flattened conv output size from the layer settings.

        Each layer maps length L to (L + 2*padding - kernel) // stride + 1.
        The result is multiplied by the number of channels after flattening.
        """
        length = self.input_len
        for _ in range(self.num_conv_layers):
            length = (length + 2 * self.padding - self.kernel_size) // self.stride + 1
            if length <= 0:
                raise ValueError(f"Non-positive length after conv: {length}")
        return length * self.channels

    def forward(self, series, static):
        """series: (N, 3, 6); static: (N, static_dim). Returns logits, shape (N,)."""
        assert series.ndim == 3 and series.shape[1:] == (self.in_channels, self.input_len)
        s = self.conv_layers(series).flatten(1)     # temporal features
        t = self.static_branch(static)              # non-temporal features
        x = self.fc_layer(torch.cat([s, t], dim=1))  # fuse the two branches
        return self.classifier(x).squeeze(-1)   # logits, shape (N,)

def train_model(model, train, val, num_epochs, batch_size, lr=LEARNING_RATE):
    """Train the model and return per-epoch training and validation loss.

    Uses Adam with binary cross-entropy. Each batch carries two inputs
    (series and static) plus labels. Validation loss is computed on the full
    validation set after each epoch, without updating weights.
    """
    S_train, X_train, y_train = train
    S_val, X_val, y_val = val

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loader = DataLoader(TensorDataset(S_train, X_train, y_train),
                        batch_size=batch_size, shuffle=True)

    train_hist, val_hist = [], []
    for epoch in range(num_epochs):
        # Training pass: forward, loss, backward, update
        model.train()
        total = 0.0
        for s_b, x_b, y_b in loader:
            logits = model(s_b, x_b)
            loss = criterion(logits, y_b)
            total += loss.item() * s_b.shape[0]    # weight by batch size

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        train_hist.append(total / S_train.shape[0])    # average loss per sample

        # Validation pass: no gradients, no weight updates
        model.eval()
        with torch.no_grad():
            val_hist.append(criterion(model(S_val, X_val), y_val).item())

    return train_hist, val_hist

def predict(model, series, static, threshold=0.5):
    """Return (hard 0/1 predictions, default probabilities).

    Probabilities come from a sigmoid over the logits; predictions are 1
    when the probability meets the threshold.
    """
    model.eval()
    with torch.no_grad():
        prob = torch.sigmoid(model(series, static)).numpy()
    return (prob >= threshold).astype(int), prob

def predict_new(art, X_df):
    """Default probabilities for raw customer rows (same columns as load_split)."""
    df = log_money(X_df)     # same log transform used in training
    s = series_tensor(df, art["series_scaler"])
    x = static_tensor(df, art["static_prep"])
    return predict(art["model"], s, x)[1]

def run_cnn():
    """Train and evaluate the CNN end to end.

    Returns (y_test, y_pred, y_prob, a dictionary with model, preprocessors, and loss histories), matching
    the return layout of the other models' run_* functions.
    """
    torch.manual_seed(SEED)     # controls weight init and batch shuffling
    np.random.seed(SEED)

    train, val, test, (series_scaler, static_prep) = prepare_tensors()
    # train[1].shape[1] is the number of static features after encoding
    model = TimeSeriesCNN(train[1].shape[1], IN_CHANNELS, NUM_STEPS, CHANNELS,
                          KERNEL_SIZE, STRIDE, PADDING, NUM_CONV_LAYERS,
                          STATIC_HIDDEN, FC_HIDDEN_DIM)

    train_hist, val_hist = train_model(model, train, val, EPOCHS, BATCH_SIZE)

    S_te, X_te, y_te = test
    y_pred, y_prob = predict(model, S_te, X_te)
    y_test = y_te.numpy().astype(int)
    return y_test, y_pred, y_prob, {"model": model, "series_scaler": series_scaler, "static_prep": static_prep,
                                    "train_hist": train_hist, "val_hist": val_hist}
    
if __name__ == "__main__":
    y_test, y_pred, y_prob, art = run_cnn()
    print("=== CNN ===")
    print(classification_report(y_test, y_pred))
    print("Test AUC:", roc_auc_score(y_test, y_prob))


