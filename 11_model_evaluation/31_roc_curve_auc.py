"""
31_roc_curve_auc.py

二値分類のしきい値を連続的に変え、ROC曲線とAUCを確認する例。

目的:
    1. しきい値ごとにTrue Positive RateとFalse Positive Rateを計算する
    2. ROC曲線を描く
    3. AUCを使って分類性能を1個の数値で確認する
"""

from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


# -----------------------------------
# 1. 乱数の固定と出力先
# -----------------------------------
torch.manual_seed(0)

output_dir = Path(__file__).resolve().parent


# -----------------------------------
# 2. クラス数に偏りがあるデータを作成
# -----------------------------------
class0_count = 400
class1_count = 100
standard_deviation = 0.8

x_class0 = (
    torch.randn(class0_count, 2) * standard_deviation
    + torch.tensor([-0.5, -0.5])
)
x_class1 = (
    torch.randn(class1_count, 2) * standard_deviation
    + torch.tensor([1.0, 1.0])
)

y_class0 = torch.zeros(class0_count, 1)
y_class1 = torch.ones(class1_count, 1)

x = torch.cat([x_class0, x_class1], dim=0)
y = torch.cat([y_class0, y_class1], dim=0)

permutation = torch.randperm(len(x))
x = x[permutation]
y = y[permutation]

train_size = int(len(x) * 0.8)
x_train = x[:train_size]
y_train = y[:train_size]
x_test = x[train_size:]
y_test = y[train_size:]

train_dataset = TensorDataset(x_train, y_train)
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
)


# -----------------------------------
# 3. 二値分類モデル
# -----------------------------------
class BinaryClassifier(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(2, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
        )

    def forward(self, features):
        return self.net(features)


def calculate_roc_point(probabilities, targets, threshold):
    """1個のしきい値に対するFPRとTPRを計算する。"""
    predictions = (probabilities >= threshold).float().reshape(-1)
    targets = targets.reshape(-1)

    true_positive = ((predictions == 1) & (targets == 1)).sum().item()
    true_negative = ((predictions == 0) & (targets == 0)).sum().item()
    false_positive = ((predictions == 1) & (targets == 0)).sum().item()
    false_negative = ((predictions == 0) & (targets == 1)).sum().item()

    actual_positive = true_positive + false_negative
    actual_negative = true_negative + false_positive

    true_positive_rate = true_positive / actual_positive
    false_positive_rate = false_positive / actual_negative

    return false_positive_rate, true_positive_rate


# -----------------------------------
# 4. モデルを学習
# -----------------------------------
model = BinaryClassifier()
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

epochs = 150

print("=== 学習開始 ===")

for epoch in range(epochs):
    model.train()
    epoch_loss_sum = 0.0
    data_count = 0

    for batch_x, batch_y in train_loader:
        logits = model(batch_x)
        loss = criterion(logits, batch_y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss_sum += loss.item() * len(batch_x)
        data_count += len(batch_x)

    average_loss = epoch_loss_sum / data_count

    if epoch % 15 == 0 or epoch == epochs - 1:
        print(f"epoch={epoch:3d} loss={average_loss:9.6f}")


# -----------------------------------
# 5. テストデータの予測確率を取得
# -----------------------------------
model.eval()

with torch.no_grad():
    test_logits = model(x_test)
    test_probabilities = torch.sigmoid(test_logits)


# -----------------------------------
# 6. しきい値ごとにROC曲線上の点を計算
# -----------------------------------
# 1.0から0.0へ下げることで、予測1の件数が少しずつ増える。
thresholds = torch.linspace(1.0, 0.0, steps=101)
false_positive_rates = []
true_positive_rates = []

for threshold in thresholds:
    false_positive_rate, true_positive_rate = calculate_roc_point(
        test_probabilities,
        y_test,
        threshold.item(),
    )
    false_positive_rates.append(false_positive_rate)
    true_positive_rates.append(true_positive_rate)


# -----------------------------------
# 7. ROC曲線の面積AUCを計算
# -----------------------------------
fpr_tensor = torch.tensor(false_positive_rates)
tpr_tensor = torch.tensor(true_positive_rates)

auc = torch.trapz(tpr_tensor, fpr_tensor).item()

print("\n=== ROC AUC ===")
print(f"AUC = {auc:.4f}")

print("\n=== 代表的なしきい値のROC座標 ===")
print("Threshold    FPR      TPR")

for threshold in [0.7, 0.5, 0.3]:
    false_positive_rate, true_positive_rate = calculate_roc_point(
        test_probabilities,
        y_test,
        threshold,
    )
    print(
        f"{threshold:9.1f} "
        f"{false_positive_rate:7.2%} "
        f"{true_positive_rate:7.2%}"
    )


# -----------------------------------
# 8. ROC曲線を表示
# -----------------------------------
fig, axis = plt.subplots(figsize=(7, 6))
axis.plot(
    false_positive_rates,
    true_positive_rates,
    marker=".",
    label=f"Model (AUC = {auc:.4f})",
)
axis.plot(
    [0.0, 1.0],
    [0.0, 1.0],
    linestyle="--",
    color="gray",
    label="Random Guess (AUC = 0.5)",
)
axis.set_xlabel("False Positive Rate")
axis.set_ylabel("True Positive Rate (Recall)")
axis.set_xlim(0.0, 1.0)
axis.set_ylim(0.0, 1.05)
axis.set_title("ROC Curve")
axis.grid(True)
axis.legend()

fig.tight_layout()
fig.savefig(output_dir / "31_roc_curve.png", dpi=150)
plt.show()
