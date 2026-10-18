"""
24_feature_standardization.py

特徴量を標準化してから分類モデルを学習する例。

目的:
    1. 特徴量ごとの平均と標準偏差を確認する
    2. 学習データの統計量だけを使って標準化する
    3. 同じ平均と標準偏差でテストデータを変換する
    4. 標準化後のデータをDataLoaderで学習する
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
# 2. 単位の大きさが異なる3クラスのデータを作成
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

# x2だけ100倍し、特徴量ごとの値の大きさが異なる状態を作る
x[:, 1] = x[:, 1] * 100.0

permutation = torch.randperm(len(x))
x = x[permutation]
y = y[permutation]

train_size = int(len(x) * 0.8)

x_train = x[:train_size]
y_train = y[:train_size]
x_test = x[train_size:]
y_test = y[train_size:]


# -----------------------------------
# 3. 学習データの平均と標準偏差で標準化
# -----------------------------------
train_mean = x_train.mean(dim=0)
train_std = x_train.std(dim=0, unbiased=False)

if torch.any(train_std == 0):
    raise ValueError("標準偏差が0の特徴量は標準化できません。")

x_train_standardized = (x_train - train_mean) / train_std
x_test_standardized = (x_test - train_mean) / train_std


# -----------------------------------
# 4. DatasetとDataLoader
# -----------------------------------
train_dataset = TensorDataset(x_train_standardized, y_train)
test_dataset = TensorDataset(x_test_standardized, y_test)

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
# 5. 3クラス分類モデル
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
# 6. モデルと学習条件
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
# 7. 標準化前後を確認
# -----------------------------------
print("=== 標準化に使用する統計量 ===")
print(f"学習データの平均       = {train_mean}")
print(f"学習データの標準偏差   = {train_std}")

print("\n=== 標準化後 ===")
print(
    "学習データの平均     = "
    f"{x_train_standardized.mean(dim=0)}"
)
print(
    "学習データの標準偏差 = "
    f"{x_train_standardized.std(dim=0, unbiased=False)}"
)
print(
    "テストデータの平均   = "
    f"{x_test_standardized.mean(dim=0)}"
)
print(f"学習データ数           = {len(train_dataset)}")
print(f"テストデータ数         = {len(test_dataset)}")


# -----------------------------------
# 8. ミニバッチ学習と評価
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
# 9. 最終評価
# -----------------------------------
print("\n=== 最終評価 ===")
print(f"Train Accuracy = {train_accuracies[-1]:.2%}")
print(f"Test  Accuracy = {test_accuracies[-1]:.2%}")


# -----------------------------------
# 10. 標準化前後の分布を可視化
# -----------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].scatter(
    x_train[:, 0].numpy(),
    x_train[:, 1].numpy(),
    c=y_train.numpy(),
    cmap="viridis",
    edgecolors="white",
)
axes[0].set_xlabel("x1")
axes[0].set_ylabel("x2")
axes[0].set_title("Before Standardization")
axes[0].grid(True)

axes[1].scatter(
    x_train_standardized[:, 0].numpy(),
    x_train_standardized[:, 1].numpy(),
    c=y_train.numpy(),
    cmap="viridis",
    edgecolors="white",
)
axes[1].set_xlabel("Standardized x1")
axes[1].set_ylabel("Standardized x2")
axes[1].set_title("After Standardization")
axes[1].grid(True)

fig.tight_layout()
fig.savefig(output_dir / "24_standardization.png", dpi=150)
plt.show()


# -----------------------------------
# 11. LossとAccuracyのグラフ
# -----------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].plot(train_losses, label="Train Loss")
axes[0].plot(test_losses, label="Test Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Cross Entropy Loss")
axes[0].set_title("Standardized Data Loss")
axes[0].legend()
axes[0].grid(True)

axes[1].plot(train_accuracies, label="Train Accuracy")
axes[1].plot(test_accuracies, label="Test Accuracy")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy")
axes[1].set_ylim(0.0, 1.05)
axes[1].set_title("Standardized Data Accuracy")
axes[1].legend()
axes[1].grid(True)

fig.tight_layout()
fig.savefig(output_dir / "24_metrics.png", dpi=150)
plt.show()
