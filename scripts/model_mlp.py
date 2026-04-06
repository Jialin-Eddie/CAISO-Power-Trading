"""MLP Neural Network for CAISO SP15 LMP Forecasting.

Walk-forward validation with strict no-lookahead-bias using get_fair_features().
"""
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "C:/Users/zhaoj/projects/面试/电力交易员/QuantStrategy/src")
from evaluation.evaluate import get_fair_features, walk_forward_splits, compute_metrics, compute_daily_ic


class MLPModel(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def train_model(
    X_train_full: np.ndarray,
    y_train_full: np.ndarray,
    input_dim: int,
    n_epochs: int = 100,
    batch_size: int = 256,
    patience: int = 10,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
) -> MLPModel:
    """Train MLP with early stopping on last 10% of train as validation."""
    split = int(len(X_train_full) * 0.9)
    X_tr, y_tr = X_train_full[:split], y_train_full[:split]
    X_val, y_val = X_train_full[split:], y_train_full[split:]

    tr_dataset = TensorDataset(
        torch.FloatTensor(X_tr), torch.FloatTensor(y_tr)
    )
    tr_loader = DataLoader(tr_dataset, batch_size=batch_size, shuffle=True)

    X_val_t = torch.FloatTensor(X_val)
    y_val_t = torch.FloatTensor(y_val)

    model = MLPModel(input_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    best_state = None
    epochs_no_improve = 0

    for epoch in range(n_epochs):
        model.train()
        for xb, yb in tr_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val_t), y_val_t).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def main() -> None:
    data_path = "C:/Users/zhaoj/projects/面试/电力交易员/QuantStrategy/data/processed/features.parquet"
    output_path = "C:/Users/zhaoj/projects/面试/电力交易员/QuantStrategy/data/processed/preds_mlp.parquet"

    print("Loading feature matrix...")
    df = pd.read_parquet(data_path)
    print(f"  Shape: {df.shape}, index range: {df.index.min()} -> {df.index.max()}")

    feature_cols = get_fair_features(df)
    print(f"  Fair features ({len(feature_cols)}): {feature_cols[:5]} ...")

    all_preds: list[dict] = []
    window_idx = 0

    for train_df, test_df in walk_forward_splits(df):
        window_idx += 1
        scaler = StandardScaler()
        X_train = scaler.fit_transform(train_df[feature_cols].fillna(0).values)
        y_train = train_df["LMP"].values
        X_test = scaler.transform(test_df[feature_cols].fillna(0).values)

        model = train_model(X_train, y_train, input_dim=len(feature_cols))

        model.eval()
        with torch.no_grad():
            preds = model(torch.FloatTensor(X_test)).numpy()

        for ts, pred, actual in zip(test_df.index, preds, test_df["LMP"].values):
            all_preds.append({"Timestamp": ts, "Predicted": float(pred), "Actual": float(actual)})

        if window_idx % 5 == 0:
            print(f"  Window {window_idx}: train={len(train_df)}, test={len(test_df)}, "
                  f"period={test_df.index[0].date()}")

    results_df = pd.DataFrame(all_preds).set_index("Timestamp")
    results_df.index = pd.DatetimeIndex(results_df.index)
    print(f"\nTotal predictions: {len(results_df)}")

    metrics = compute_metrics(results_df["Actual"].values, results_df["Predicted"].values)
    daily_ic_df = compute_daily_ic(results_df)
    daily_ic_mean = daily_ic_df["IC"].mean()

    print("\n=== MLP Walk-Forward Results ===")
    print(f"  RMSE:          {metrics['RMSE']:.4f}")
    print(f"  MAE:           {metrics['MAE']:.4f}")
    print(f"  IC (Spearman): {metrics['IC']:.4f}")
    print(f"  Daily IC mean: {daily_ic_mean:.4f}")
    print(f"  Pearson R:     {metrics['Pearson_R']:.4f}")
    print(f"  MAPE:          {metrics['MAPE']:.2f}%")
    print(f"  Direction%:    {metrics['Direction%']:.2f}%")

    results_df.to_parquet(output_path)
    print(f"\nPredictions saved to: {output_path}")


if __name__ == "__main__":
    main()
