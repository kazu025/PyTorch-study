"""
27_missing_values.py

特徴量の欠損値を学習データの平均で補完する例。

目的:
    1. torch.isnanで欠損値を検出する
    2. torch.nanmeanでNaNを除外した平均を求める
    3. 学習データの列平均で欠損値を補完する
    4. テストデータにも学習データの列平均を使う
    5. 欠損値がないことを確認してから学習する

   --------------------------------------------------
    学習データとテストデータへランダムに欠損値を作り、
    学習データから求めた特徴量ごとの平均値で、
    両方の欠損値を補完している。
   --------------------------------------------------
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
# 2. 3クラスのデータを作成
# -----------------------------------
samples_per_class = 100
standard_deviation = 0.6

x_class0 = (
    torch.randn(samples_per_class, 2) * standard_deviation
    + torch.tensor([-1.5, -1.0])
)
x_class1 = (
    torch.randn(samples_per_class, 2) * standard_deviation
    + torch.tensor([1.5, -1.0])
)
x_class2 = (
    torch.randn(samples_per_class, 2) * standard_deviation
    + torch.tensor([0.0, 1.5])
)

y_class0 = torch.zeros(samples_per_class, dtype=torch.long)
y_class1 = torch.ones(samples_per_class, dtype=torch.long)
y_class2 = torch.full(
    (samples_per_class,),
    2,
    dtype=torch.long,
)

x = torch.cat([x_class0, x_class1, x_class2], dim=0)
y = torch.cat([y_class0, y_class1, y_class2], dim=0)

permutation = torch.randperm(len(x))
x = x[permutation]
y = y[permutation]

train_size = int(len(x) * 0.8)

x_train = x[:train_size]
y_train = y[:train_size]
x_test = x[train_size:]
y_test = y[train_size:]

# -----------------------------------
# 3. 特徴量の一部を欠損値NaNにする
# -----------------------------------
missing_rate = 0.10

train_missing_mask = torch.rand(x_train.shape) < missing_rate
test_missing_mask = torch.rand(x_test.shape) < missing_rate

x_train_missing = x_train.clone()
x_test_missing = x_test.clone()

x_train_missing[train_missing_mask] = float("nan")
x_test_missing[test_missing_mask] = float("nan")


# -----------------------------------
# 4. 学習データの平均で欠損値を補完
# -----------------------------------
train_fill_values = torch.nanmean(x_train_missing, dim=0)


def fill_missing_values(features, fill_values):
    """NaNの位置を、特徴量ごとの補完値で置き換える。"""
    missing_mask = torch.isnan(features)
    return torch.where(missing_mask, fill_values, features)


x_train_filled = fill_missing_values(
    x_train_missing,
    train_fill_values,
)
x_test_filled = fill_missing_values(
    x_test_missing,
    train_fill_values,
)

if torch.isnan(x_train_filled).any() or torch.isnan(x_test_filled).any():
    raise ValueError("補完後のデータに欠損値が残っています。")


# -----------------------------------
# 5. DatasetとDataLoader
# -----------------------------------
train_dataset = TensorDataset(x_train_filled, y_train)
test_dataset = TensorDataset(x_test_filled, y_test)

batch_size = 32

train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,
)

test_loader = DataLoader(
    test_dataset,
    batch_size=batch_size,
    shuffle=False,
)


# -----------------------------------
# 6. 3クラス分類モデル
# -----------------------------------
class MulticlassClassifier(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(2, 16),
            nn.ReLU(),
            nn.Linear(16, 3),
        )

    def forward(self, x):
        return self.net(x)


def evaluate_model(model, data_loader, criterion):
    """DataLoader内の全データについてLossとAccuracyを計算する。"""
    model.eval()

    loss_sum = 0.0
    correct_count = 0
    data_count = 0

    with torch.no_grad():
        for batch_x, batch_y in data_loader:
            logits = model(batch_x)
            loss = criterion(logits, batch_y)

            loss_sum += loss.item() * len(batch_x)

            predictions = torch.argmax(logits, dim=1)
            correct_count += (predictions == batch_y).sum().item()
            data_count += len(batch_x)

    average_loss = loss_sum / data_count
    accuracy = correct_count / data_count

    return average_loss, accuracy


# -----------------------------------
# 7. モデルと学習条件
# -----------------------------------
model = MulticlassClassifier()
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

epochs = 150

train_losses = []
test_losses = []
train_accuracies = []
test_accuracies = []


# -----------------------------------
# 8. 欠損値と補完結果を確認
# -----------------------------------
train_missing_counts = torch.isnan(x_train_missing).sum(dim=0)
test_missing_counts = torch.isnan(x_test_missing).sum(dim=0)

print("=== 欠損値 ===")
print(f"欠損させる割合         = {missing_rate:.0%}")
print(f"学習データの欠損数     = {train_missing_counts}")
print(f"テストデータの欠損数   = {test_missing_counts}")
print(f"学習データから求めた平均 = {train_fill_values}")
print(
    "補完後の学習データNaN数 = "
    f"{torch.isnan(x_train_filled).sum().item()}"
)
print(
    "補完後のテストデータNaN数 = "
    f"{torch.isnan(x_test_filled).sum().item()}"
)


# -----------------------------------
# 9. ミニバッチ学習と評価
# -----------------------------------
print("\n=== 学習開始 ===")

for epoch in range(epochs):
    model.train()

    for batch_x, batch_y in train_loader:
        logits = model(batch_x)
        loss = criterion(logits, batch_y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    train_loss, train_accuracy = evaluate_model(
        model,
        train_loader,
        criterion,
    )
    test_loss, test_accuracy = evaluate_model(
        model,
        test_loader,
        criterion,
    )

    train_losses.append(train_loss)
    test_losses.append(test_loss)
    train_accuracies.append(train_accuracy)
    test_accuracies.append(test_accuracy)

    if epoch % 15 == 0 or epoch == epochs - 1:
        print(
            f"epoch={epoch:3d} "
            f"train_loss={train_loss:9.6f} "
            f"test_loss={test_loss:9.6f} "
            f"test_acc={test_accuracy:6.2%}"
        )


# -----------------------------------
# 10. 最終評価
# -----------------------------------
print("\n=== 最終評価 ===")
print(f"Train Accuracy = {train_accuracies[-1]:.2%}")
print(f"Test  Accuracy = {test_accuracies[-1]:.2%}")


# -----------------------------------
# 11. LossとAccuracyのグラフ
# -----------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].plot(train_losses, label="Train Loss")
axes[0].plot(test_losses, label="Test Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Cross Entropy Loss")
axes[0].set_title("Mean Imputation Loss")
axes[0].legend()
axes[0].grid(True)

axes[1].plot(train_accuracies, label="Train Accuracy")
axes[1].plot(test_accuracies, label="Test Accuracy")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy")
axes[1].set_ylim(0.0, 1.05)
axes[1].set_title("Mean Imputation Accuracy")
axes[1].legend()
axes[1].grid(True)

fig.tight_layout()
fig.savefig(output_dir / "27_metrics.png", dpi=150)
plt.show()
