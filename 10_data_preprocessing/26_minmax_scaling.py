"""
26_minmax_scaling.py

Min-Max Scalingで特徴量を0から1の範囲へ変換する例。

目的:
    1. 学習データの特徴量ごとの最小値と最大値を求める
    2. 学習データを0から1の範囲へ変換する
    3. テストデータにも学習データの最小値と最大値を使う
    4. 変換後のデータを使って分類モデルを学習する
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

# x2だけ100倍し、特徴量ごとの尺度が異なる状態を作る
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
# 3. 学習データの最小値と最大値で変換
# -----------------------------------
train_min = x_train.min(dim=0).values
train_max = x_train.max(dim=0).values
train_range = train_max - train_min

if torch.any(train_range == 0):
    raise ValueError("最大値と最小値が同じ特徴量は変換できません。")

x_train_scaled = (x_train - train_min) / train_range
x_test_scaled = (x_test - train_min) / train_range


# -----------------------------------
# 4. DatasetとDataLoader
# -----------------------------------
train_dataset = TensorDataset(x_train_scaled, y_train)
test_dataset = TensorDataset(x_test_scaled, y_test)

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
# 7. Min-Max Scaling前後を確認
# -----------------------------------
print("=== Min-Max Scalingに使用する値 ===")
print(f"学習データの最小値 = {train_min}")
print(f"学習データの最大値 = {train_max}")

print("\n=== 変換後の範囲 ===")
print(f"学習データの最小値 = {x_train_scaled.min(dim=0).values}")
print(f"学習データの最大値 = {x_train_scaled.max(dim=0).values}")
print(f"テストデータの最小値 = {x_test_scaled.min(dim=0).values}")
print(f"テストデータの最大値 = {x_test_scaled.max(dim=0).values}")
print(f"学習データ数         = {len(train_dataset)}")
print(f"テストデータ数       = {len(test_dataset)}")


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
# 10. 変換前後の分布を可視化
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
axes[0].set_title("Before Min-Max Scaling")
axes[0].grid(True)

axes[1].scatter(
    x_train_scaled[:, 0].numpy(),
    x_train_scaled[:, 1].numpy(),
    c=y_train.numpy(),
    cmap="viridis",
    edgecolors="white",
)
axes[1].set_xlabel("Scaled x1")
axes[1].set_ylabel("Scaled x2")
axes[1].set_title("After Min-Max Scaling")
axes[1].grid(True)

fig.tight_layout()
fig.savefig(output_dir / "26_minmax_scaling.png", dpi=150)
plt.show()


# -----------------------------------
# 11. LossとAccuracyのグラフ
# -----------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].plot(train_losses, label="Train Loss")
axes[0].plot(test_losses, label="Test Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Cross Entropy Loss")
axes[0].set_title("Min-Max Scaled Data Loss")
axes[0].legend()
axes[0].grid(True)

axes[1].plot(train_accuracies, label="Train Accuracy")
axes[1].plot(test_accuracies, label="Test Accuracy")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy")
axes[1].set_ylim(0.0, 1.05)
axes[1].set_title("Min-Max Scaled Data Accuracy")
axes[1].legend()
axes[1].grid(True)

fig.tight_layout()
fig.savefig(output_dir / "26_metrics.png", dpi=150)
plt.show()
