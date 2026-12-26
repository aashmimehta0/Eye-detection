import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

df = pd.read_csv("fatigue_session_log.csv")
print(f"Loaded {len(df)} frames from fatigue_session_log.csv")

df["ear_diff"] = (df["left_ear"] - df["right_ear"]).abs()
df["ear_roll_mean_10"] = df["avg_ear"].rolling(window=10, min_periods=1).mean()
df["ear_roll_std_10"] = (
    df["avg_ear"].rolling(window=10, min_periods=1).std().fillna(0)
)
df["ear_roll_min_15"] = df["avg_ear"].rolling(window=15, min_periods=1).min()

df["target"] = (df["status"] == "DROWSINESS ALERT!").astype(int)
print("Class distribution:\n", df["target"].value_counts())

FEATURES = [
    "left_ear",
    "right_ear",
    "avg_ear",
    "ear_diff",
    "ear_roll_mean_10",
    "ear_roll_std_10",
    "ear_roll_min_15",
]

X = df[FEATURES].values
y = df["target"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

joblib.dump(scaler, "scaler.joblib")

train_ds = TensorDataset(
    torch.tensor(X_train_scaled, dtype=torch.float32),
    torch.tensor(y_train, dtype=torch.float32).unsqueeze(1),
)
train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)

class FatigueNet(nn.Module):

  def __init__(self, input_dim):
    super().__init__()
    self.net = nn.Sequential(
        nn.Linear(input_dim, 32),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(32, 16),
        nn.ReLU(),
        nn.Linear(16, 1),
    )

  def forward(self, x):
    return self.net(x)


model = FatigueNet(input_dim=len(FEATURES))

num_neg = (y_train == 0).sum()
num_pos = max((y_train == 1).sum(), 1)
pos_weight = torch.tensor([num_neg / num_pos], dtype=torch.float32)

criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.Adam(model.parameters(), lr=0.005)

EPOCHS = 40
for epoch in range(1, EPOCHS + 1):
  model.train()
  total_loss = 0.0
  for batch_x, batch_y in train_loader:
    optimizer.zero_grad()
    logits = model(batch_x)
    loss = criterion(logits, batch_y)
    loss.backward()
    optimizer.step()
    total_loss += loss.item()

  if epoch % 10 == 0:
    print(f"Epoch {epoch}/{EPOCHS} | Loss: {total_loss / len(train_loader):.4f}")

model.eval()
with torch.no_grad():
  test_logits = model(torch.tensor(X_test_scaled, dtype=torch.float32))
  test_probs = torch.sigmoid(test_logits).numpy().flatten()
  test_preds = (test_probs >= 0.5).astype(int)

print("\n--- Neural Network Test Evaluation ---")
print(
    classification_report(
        y_test, test_preds, target_names=["Alert", "Drowsy"], zero_division=0
    )
)
if len(np.unique(y_test)) > 1:
  print(f"ROC-AUC Score: {roc_auc_score(y_test, test_probs):.4f}")

torch.save(model.state_dict(), "fatigue_nn.pth")
print("\nSaved trained PyTorch model to fatigue_nn.pth and scaler.joblib!")