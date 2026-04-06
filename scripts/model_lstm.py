"""LSTM model for CAISO SP15 LMP forecasting with walk-forward validation.

Uses 24-hour lookback sequences to predict next hour LMP.
No lookahead bias: only fair features, time-based splits.
"""
import sys
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

sys.path.insert(0, "C:/Users/zhaoj/projects/面试/电力交易员/QuantStrategy")
from src.evaluation.evaluate import (
    get_fair_features,
    walk_forward_splits,
    compute_metrics,
    compute_daily_ic,
)

SEQ_LEN = 24
HIDDEN_DIM = 64
NUM_LAYERS = 2
DROPOUT = 0.2
EPOCHS = 50
BATCH_SIZE = 128
LR = 1e-3
PATIENCE = 5


class LSTMModel(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim, hidden_dim, num_layers=num_layers,
            batch_first=True, dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        return self.fc(out).squeeze(-1)


def create_sequences(X: np.ndarray, y: np.ndarray, seq_len: int = 24):
    Xs, ys = [], []
    for i in range(seq_len, len(X)):
        Xs.append(X[i - seq_len:i])
        ys.append(y[i])
    return np.array(Xs, dtype=np.float32), np.array(ys, dtype=np.float32)


def train_lstm(model: nn.Module, X_train: np.ndarray, y_train: np.ndarray) -> nn.Module:
    """Train LSTM with early stopping on last 10% of train as validation."""
    val_size = max(SEQ_LEN + 1, int(len(X_train) * 0.1))
    X_tr, X_val = X_train[:-val_size], X_train[-val_size:]
    y_tr, y_val = y_train[:-val_size], y_train[-val_size:]

    if len(X_tr) == 0:
        return model

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()

    X_tr_t = torch.from_numpy(X_tr)
    y_tr_t = torch.from_numpy(y_tr)
    X_val_t = torch.from_numpy(X_val)
    y_val_t = torch.from_numpy(y_val)

    best_val_loss = float("inf")
    best_state = None
    patience_count = 0

    model.train()
    for epoch in range(EPOCHS):
        perm = torch.randperm(len(X_tr_t))
        epoch_loss = 0.0
        n_batches = 0
        for start in range(0, len(X_tr_t), BATCH_SIZE):
            idx = perm[start:start + BATCH_SIZE]
            xb, yb = X_tr_t[idx], y_tr_t[idx]
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1

        model.eval()
        with torch.no_grad():
            val_pred = model(X_val_t)
            val_loss = criterion(val_pred, y_val_t).item()
        model.train()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= PATIENCE:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def main():
    data_path = "C:/Users/zhaoj/projects/面试/电力交易员/QuantStrategy/data/processed/features.parquet"
    out_path = "C:/Users/zhaoj/projects/面试/电力交易员/QuantStrategy/data/processed/preds_lstm.parquet"

    print("Loading features...")
    df = pd.read_parquet(data_path)
    feature_cols = get_fair_features(df)
    print(f"Fair features: {len(feature_cols)} columns")
    print(f"Data range: {df.index.min()} -> {df.index.max()}")

    all_preds = []
    window_idx = 0

    for train_df, test_df in walk_forward_splits(df):
        window_idx += 1

        X_train_raw = train_df[feature_cols].values.astype(np.float32)
        y_train_raw = train_df["LMP"].values.astype(np.float32)
        X_test_raw = test_df[feature_cols].values.astype(np.float32)
        y_test_raw = test_df["LMP"].values.astype(np.float32)

        scaler = StandardScaler()
        X_train_sc = scaler.fit_transform(X_train_raw)
        X_test_sc = scaler.transform(X_test_raw)

        X_seq_tr, y_seq_tr = create_sequences(X_train_sc, y_train_raw, SEQ_LEN)
        if len(X_seq_tr) < BATCH_SIZE:
            print(f"Window {window_idx}: not enough train sequences ({len(X_seq_tr)}), skipping")
            continue

        model = LSTMModel(input_dim=len(feature_cols), hidden_dim=HIDDEN_DIM,
                          num_layers=NUM_LAYERS, dropout=DROPOUT)
        model = train_lstm(model, X_seq_tr, y_seq_tr)

        combined_raw = np.vstack([X_train_raw[-SEQ_LEN:], X_test_raw])
        combined_sc = scaler.transform(combined_raw)
        X_seq_te, _ = create_sequences(combined_sc, np.zeros(len(combined_sc)), SEQ_LEN)

        n_test = len(X_test_raw)
        if len(X_seq_te) < n_test:
            print(f"Window {window_idx}: insufficient test sequences, skipping")
            continue

        X_seq_te = X_seq_te[-n_test:]

        model.eval()
        with torch.no_grad():
            preds = model(torch.from_numpy(X_seq_te)).numpy()

        for i, (ts, actual, pred) in enumerate(zip(test_df.index, y_test_raw, preds)):
            all_preds.append({"Time": ts, "Actual": actual, "Predicted": pred})

        print(f"Window {window_idx}: {test_df.index[0].date()} | train={len(X_seq_tr)} seqs | test={n_test} hrs", end="")
        window_rmse = np.sqrt(np.mean((y_test_raw - preds) ** 2))
        print(f" | RMSE={window_rmse:.2f}")

    if not all_preds:
        print("No predictions generated!")
        return

    results_df = pd.DataFrame(all_preds).set_index("Time")
    results_df.index = pd.DatetimeIndex(results_df.index)

    print("\n=== LSTM Walk-Forward Results ===")
    metrics = compute_metrics(results_df["Actual"].values, results_df["Predicted"].values)
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    daily_ic = compute_daily_ic(results_df)
    mean_daily_ic = daily_ic["IC"].mean()
    print(f"  Daily IC Mean: {mean_daily_ic:.4f}")
    print(f"  Total predictions: {len(results_df)}")

    results_df.to_parquet(out_path)
    print(f"\nPredictions saved to: {out_path}")


if __name__ == "__main__":
    main()
