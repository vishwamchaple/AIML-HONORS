"""Optional PyTorch multi-horizon demand forecaster with optional FastAI wrapper."""
import numpy as np

def train_torch_forecaster(demand, sku, epochs=15, lookback=14, horizon=7):
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError as exc:
        raise RuntimeError("Install PyTorch first: pip install torch") from exc

    series = (demand[demand.sku == sku].sort_values("day")
              .customer_demand.to_numpy(dtype=np.float32))
    if len(series) <= lookback + horizon + 10:
        raise ValueError("Not enough demand history for deep-learning windows.")
    mean, std = float(series.mean()), float(series.std() + 1e-6)
    z = (series - mean) / std
    X, y = [], []
    for i in range(lookback, len(z)-horizon+1):
        X.append(z[i-lookback:i]); y.append(z[i:i+horizon])
    X = np.asarray(X, dtype=np.float32)[...,None]
    y = np.asarray(y, dtype=np.float32)
    split = int(len(X)*.8)
    train_ds = TensorDataset(torch.from_numpy(X[:split]), torch.from_numpy(y[:split]))
    loader = DataLoader(train_ds, batch_size=32, shuffle=False)

    class MultiHorizonNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(input_size=1, hidden_size=32, batch_first=True)
            self.head = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, horizon))
        def forward(self, x):
            _, (h, _) = self.lstm(x)
            return self.head(h[-1])

    model = MultiHorizonNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    loss_fn = nn.MSELoss()
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(X[split:])).numpy()*std + mean
    actual = y[split:]*std + mean
    mae = float(np.mean(np.abs(pred-actual)))
    result = {"sku": sku, "model": "PyTorch-LSTM-multi-horizon",
              "horizon": horizon, "test_mae": mae, "epochs": epochs}
    return model, result, pred, actual

def fastai_compatibility_check():
    """Confirms FastAI availability; the PyTorch model remains the primary DL model."""
    try:
        import fastai
        return {"available": True, "version": fastai.__version__}
    except ImportError:
        return {"available": False, "message": "Optional: pip install fastai"}


def train_fastai_forecaster(demand, sku, epochs=8, lookback=14, horizon=7):
    """Train the same multi-horizon LSTM through FastAI's Learner API."""
    try:
        import torch
        from torch import nn
        from torch.utils.data import TensorDataset
        from fastai.data.core import DataLoaders
        from fastai.learner import Learner
        from fastai.losses import MSELossFlat
        from fastai.optimizer import Adam
    except ImportError as exc:
        raise RuntimeError("Install torch and fastai: pip install torch fastai") from exc

    series = (demand[demand.sku == sku].sort_values("day")
              .customer_demand.to_numpy(dtype=np.float32))
    mean, std = float(series.mean()), float(series.std() + 1e-6)
    z = (series - mean) / std
    X, y = [], []
    for i in range(lookback, len(z)-horizon+1):
        X.append(z[i-lookback:i]); y.append(z[i:i+horizon])
    X = np.asarray(X, dtype=np.float32)[..., None]
    y = np.asarray(y, dtype=np.float32)
    split = int(len(X)*.8)
    train_ds = TensorDataset(torch.from_numpy(X[:split]), torch.from_numpy(y[:split]))
    valid_ds = TensorDataset(torch.from_numpy(X[split:]), torch.from_numpy(y[split:]))
    dls = DataLoaders.from_dsets(train_ds, valid_ds, bs=32, shuffle=False)

    class FastAIMultiHorizonNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(1, 32, batch_first=True)
            self.head = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, horizon))
        def forward(self, x):
            _, (hidden, _) = self.lstm(x)
            return self.head(hidden[-1])

    learner = Learner(dls, FastAIMultiHorizonNet(), loss_func=MSELossFlat(), opt_func=Adam)
    learner.fit(epochs, lr=3e-3)
    learner.model.eval()
    with torch.no_grad():
        pred = learner.model(torch.from_numpy(X[split:])).cpu().numpy()*std + mean
    actual = y[split:]*std + mean
    return learner, {"sku": sku, "model": "FastAI-LSTM-multi-horizon",
                     "horizon": horizon, "test_mae": float(np.mean(np.abs(pred-actual))),
                     "epochs": epochs}
