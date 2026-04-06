"""Train TCN and Transformer models for CAISO SP15 LMP forecasting.

Walk-forward validation, no lookahead bias, sequence length = 24.
Outputs: data/processed/preds_tcn.parquet, data/processed/preds_transformer.parquet
"""
import gc
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "C:/Users/zhaoj/projects/面试/电力交易员/QuantStrategy/src")
from evaluation.evaluate import (
    get_fair_features,
    walk_forward_splits,
    compute_metrics,
    compute_daily_ic,
)

DATA_PATH = "C:/Users/zhaoj/projects/面试/电力交易员/QuantStrategy/data/processed/features.parquet"
OUT_TCN = "C:/Users/zhaoj/projects/面试/电力交易员/QuantStrategy/data/processed/preds_tcn.parquet"
OUT_TRANSFORMER = "C:/Users/zhaoj/projects/面试/电力交易员/QuantStrategy/data/processed/preds_transformer.parquet"

SEQ_LEN = 24
EPOCHS = 20
BATCH_SIZE = 512
LR = 1e-3
PATIENCE = 5
VAL_FRAC = 0.1
MAX_TRAIN_SEQS = 5000  # cap sequences per fold to keep CPU runtime manageable
DEVICE = torch.device("cpu")


# ---------------------------------------------------------------------------
# Architectures
# ---------------------------------------------------------------------------

class CausalConv1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size,
                              dilation=dilation, padding=self.padding)
        self.bn = nn.BatchNorm1d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        out = out[:, :, :x.size(2)]  # trim future (causal)
        return torch.relu(self.bn(out))


class TCNModel(nn.Module):
    def __init__(self, input_dim: int, num_channels=(64, 64, 32), kernel_size: int = 3):
        super().__init__()
        layers = []
        in_ch = input_dim
        for i, out_ch in enumerate(num_channels):
            dilation = 2 ** i
            layers.append(CausalConv1d(in_ch, out_ch, kernel_size, dilation))
            in_ch = out_ch
        self.tcn = nn.Sequential(*layers)
        self.fc = nn.Linear(num_channels[-1], 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)   # (batch, features, seq_len)
        out = self.tcn(x)
        out = out[:, :, -1]      # last timestep
        return self.fc(out).squeeze(-1)


class TransformerModel(nn.Module):
    def __init__(self, input_dim: int, d_model: int = 64, nhead: int = 4,
                 num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_encoding = nn.Parameter(torch.randn(1, SEQ_LEN, d_model) * 0.1)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=128,
            dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x) + self.pos_encoding[:, :x.size(1), :]
        out = self.transformer(x)
        out = out[:, -1, :]      # last timestep
        return self.fc(out).squeeze(-1)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def create_sequences(X: np.ndarray, y: np.ndarray, seq_len: int = SEQ_LEN):
    Xs, ys = [], []
    for i in range(seq_len, len(X)):
        Xs.append(X[i - seq_len:i])
        ys.append(y[i])
    return np.array(Xs, dtype=np.float32), np.array(ys, dtype=np.float32)


def make_loader(X_seq: np.ndarray, y_seq: np.ndarray, batch_size: int, shuffle: bool):
    dataset = torch.utils.data.TensorDataset(
        torch.tensor(X_seq), torch.tensor(y_seq)
    )
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def train_model(model: nn.Module, X_tr: np.ndarray, y_tr: np.ndarray) -> nn.Module:
    """Train with early stopping on last VAL_FRAC of training data."""
    val_size = max(SEQ_LEN + 1, int(len(y_tr) * VAL_FRAC))
    X_t, y_t = X_tr[:-val_size], y_tr[:-val_size]
    X_v, y_v = X_tr[-val_size:], y_tr[-val_size:]

    loader_t = make_loader(X_t, y_t, BATCH_SIZE, shuffle=True)
    loader_v = make_loader(X_v, y_v, BATCH_SIZE, shuffle=False)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()
    best_val, patience_count, best_state = float("inf"), 0, None

    model.train()
    for epoch in range(EPOCHS):
        for xb, yb in loader_t:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        # Validation
        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in loader_v:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                val_losses.append(criterion(model(xb), yb).item())
        val_loss = np.mean(val_losses)
        model.train()

        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= PATIENCE:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def predict(model: nn.Module, X_seq: np.ndarray) -> np.ndarray:
    model.eval()
    preds = []
    loader = make_loader(X_seq, np.zeros(len(X_seq), dtype=np.float32), BATCH_SIZE, shuffle=False)
    with torch.no_grad():
        for xb, _ in loader:
            preds.append(model(xb.to(DEVICE)).cpu().numpy())
    return np.concatenate(preds)


# ---------------------------------------------------------------------------
# Walk-forward loop for a single model class
# ---------------------------------------------------------------------------

def run_walk_forward(df: pd.DataFrame, feat_cols: list, model_class, model_kwargs: dict,
                     model_name: str) -> pd.DataFrame:
    all_results = []
    fold_count = 0

    for train_df, test_df in walk_forward_splits(df):
        fold_count += 1

        # Scale — fit on train only (no lookahead)
        scaler = StandardScaler()
        X_train_raw = scaler.fit_transform(train_df[feat_cols].values.astype(np.float32))
        X_test_raw = scaler.transform(test_df[feat_cols].values.astype(np.float32))

        y_train = train_df["LMP"].values.astype(np.float32)
        y_test = test_df["LMP"].values.astype(np.float32)

        # Build train sequences — subsample if too many (keep recent data, temporally ordered)
        X_tr_seq, y_tr_seq = create_sequences(X_train_raw, y_train)
        if len(X_tr_seq) > MAX_TRAIN_SEQS:
            X_tr_seq = X_tr_seq[-MAX_TRAIN_SEQS:]
            y_tr_seq = y_tr_seq[-MAX_TRAIN_SEQS:]

        # Build test sequences: prepend last SEQ_LEN rows of train as context
        # so every test row gets a full sequence window
        context_X = X_train_raw[-SEQ_LEN:]
        context_y = y_train[-SEQ_LEN:]
        X_test_with_ctx = np.concatenate([context_X, X_test_raw], axis=0)
        y_test_with_ctx = np.concatenate([context_y, y_test], axis=0)
        X_te_seq, y_te_seq = create_sequences(X_test_with_ctx, y_test_with_ctx)

        if len(X_te_seq) == 0:
            continue

        # Instantiate and train
        input_dim = len(feat_cols)
        model = model_class(input_dim=input_dim, **model_kwargs).to(DEVICE)
        model = train_model(model, X_tr_seq, y_tr_seq)

        # Predict — y_te_seq aligns with test_df rows (context prepended, so index starts at 0)
        preds = predict(model, X_te_seq)
        idx = test_df.index[:len(preds)]
        actual = y_te_seq[:len(preds)]

        fold_df = pd.DataFrame({
            "Predicted": preds,
            "Actual": actual,
        }, index=idx)
        all_results.append(fold_df)

        print(f"  {model_name} fold {fold_count}: test rows={len(fold_df)}", flush=True)

        # Free memory
        del model, X_tr_seq, X_te_seq, scaler
        gc.collect()

    if not all_results:
        raise RuntimeError(f"No results for {model_name}")

    results_df = pd.concat(all_results).sort_index()
    results_df = results_df[~results_df.index.duplicated(keep="first")]
    return results_df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("Loading features...", flush=True)
    df = pd.read_parquet(DATA_PATH)
    feat_cols = get_fair_features(df)
    print(f"Feature count: {len(feat_cols)}, rows: {len(df)}", flush=True)

    # --- TCN ---
    print("\n=== Training TCN ===", flush=True)
    tcn_kwargs = {"num_channels": [32, 32, 16], "kernel_size": 3}
    tcn_results = run_walk_forward(df, feat_cols, TCNModel, tcn_kwargs, "TCN")
    tcn_results.to_parquet(OUT_TCN)
    print(f"Saved TCN predictions -> {OUT_TCN}", flush=True)

    metrics_tcn = compute_metrics(tcn_results["Actual"].values, tcn_results["Predicted"].values)
    daily_ic_tcn = compute_daily_ic(tcn_results)
    print("\n--- TCN Final Metrics ---")
    print(f"  RMSE:         {metrics_tcn['RMSE']:.4f}")
    print(f"  MAE:          {metrics_tcn['MAE']:.4f}")
    print(f"  IC (Spearman):{metrics_tcn['IC']:.4f}")
    print(f"  Daily IC mean:{daily_ic_tcn['IC'].mean():.4f}")

    # --- Transformer ---
    print("\n=== Training Transformer ===", flush=True)
    transformer_kwargs = {"d_model": 32, "nhead": 4, "num_layers": 2, "dropout": 0.1}
    tf_results = run_walk_forward(df, feat_cols, TransformerModel, transformer_kwargs, "Transformer")
    tf_results.to_parquet(OUT_TRANSFORMER)
    print(f"Saved Transformer predictions -> {OUT_TRANSFORMER}", flush=True)

    metrics_tf = compute_metrics(tf_results["Actual"].values, tf_results["Predicted"].values)
    daily_ic_tf = compute_daily_ic(tf_results)
    print("\n--- Transformer Final Metrics ---")
    print(f"  RMSE:         {metrics_tf['RMSE']:.4f}")
    print(f"  MAE:          {metrics_tf['MAE']:.4f}")
    print(f"  IC (Spearman):{metrics_tf['IC']:.4f}")
    print(f"  Daily IC mean:{daily_ic_tf['IC'].mean():.4f}")

    print("\nDone.", flush=True)


if __name__ == "__main__":
    main()
