"""
21_minibatch_training.py

TensorDatasetとDataLoaderを使ったミニバッチ学習。

目的:
    1. 入力データと正解ラベルをDatasetにまとめる
    2. DataLoaderでデータをミニバッチに分ける
    3. shuffle=Trueでエポックごとに順序を並べ替える
    4. ミニバッチごとにパラメータを更新する
    5. エポック全体のLossとAccuracyを集計する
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
# 3. DatasetとDataLoader
# -----------------------------------
# TensorDataset: 入力データを正解ラベルをセットで管理するための入れ物
# 入力ラベルと正解ラベルが組にして管理できる
train_dataset = TensorDataset(x_train, y_train)

batch_size = 32
# DataLoader: セットにしたデータを順番に取り出せる
train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,
)


# -----------------------------------
# 4. 3クラス分類モデル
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


def calculate_accuracy(logits, targets):
    predictions = torch.argmax(logits, dim=1)
    is_correct = predictions == targets

    return is_correct.float().mean().item()


# -----------------------------------
# 5. モデルと学習条件
# -----------------------------------
model = MulticlassClassifier()
criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01,
)

epochs = 200

train_losses = []
test_losses = []
train_accuracies = []
test_accuracies = []


# -----------------------------------
# 6. データ構成を確認
# -----------------------------------
print("=== データ ===")
print(f"全データ数       = {len(x)}")
print(f"学習データ数     = {len(train_dataset)}")
print(f"テストデータ数   = {len(x_test)}")
print(f"Batch Size       = {batch_size}")
print(f"1エポックのBatch数 = {len(train_loader)}")

first_batch_x, first_batch_y = next(iter(train_loader))

print("\n=== 最初のBatch ===")
print(f"入力のshape = {tuple(first_batch_x.shape)}")
print(f"正解のshape = {tuple(first_batch_y.shape)}")


# -----------------------------------
# 7. ミニバッチ学習
# -----------------------------------
print("\n=== 学習開始 ===")

for epoch in range(epochs):
    model.train()

    epoch_loss_sum = 0.0
    epoch_correct_count = 0

    for batch_x, batch_y in train_loader:
        logits = model(batch_x)
        loss = criterion(logits, batch_y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Batch平均Lossをデータ数倍し、エポック全体の合計へ加える
        epoch_loss_sum += loss.item() * len(batch_x)

        predictions = torch.argmax(logits, dim=1)
        epoch_correct_count += (predictions == batch_y).sum().item()

    # Batchごとの結果を、エポック全体の平均へ変換する
    epoch_train_loss = epoch_loss_sum / len(train_dataset)
    epoch_train_accuracy = epoch_correct_count / len(train_dataset)

    model.eval()

    with torch.no_grad():
        test_logits = model(x_test)
        test_loss = criterion(test_logits, y_test).item()
        test_accuracy = calculate_accuracy(test_logits, y_test)

    train_losses.append(epoch_train_loss)
    test_losses.append(test_loss)
    train_accuracies.append(epoch_train_accuracy)
    test_accuracies.append(test_accuracy)

    if epoch % 20 == 0 or epoch == epochs - 1:
        print(
            f"epoch={epoch:3d} "
            f"train_loss={epoch_train_loss:9.6f} "
            f"test_loss={test_loss:9.6f} "
            f"test_acc={test_accuracy:6.2%}"
        )


# -----------------------------------
# 8. 最終評価
# -----------------------------------
print("\n=== 最終評価 ===")
print(f"Train Accuracy = {train_accuracies[-1]:.2%}")
print(f"Test  Accuracy = {test_accuracies[-1]:.2%}")


# -----------------------------------
# 9. LossとAccuracyのグラフ
# -----------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].plot(train_losses, label="Train Loss")
axes[0].plot(test_losses, label="Test Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Cross Entropy Loss")
axes[0].set_title("Mini-batch Training Loss")
axes[0].legend()
axes[0].grid(True)

axes[1].plot(train_accuracies, label="Train Accuracy")
axes[1].plot(test_accuracies, label="Test Accuracy")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy")
axes[1].set_ylim(0.0, 1.05)
axes[1].set_title("Mini-batch Training Accuracy")
axes[1].legend()
axes[1].grid(True)

fig.tight_layout()
fig.savefig(output_dir / "21_metrics.png", dpi=150)
plt.show()


# -----------------------------------
# 10. 決定領域のグラフ
# -----------------------------------
x1_values = torch.linspace(-3.5, 3.5, 250)
x2_values = torch.linspace(-3.5, 3.5, 250)
x1_grid, x2_grid = torch.meshgrid(
    x1_values,
    x2_values,
    indexing="xy",
)

grid_points = torch.stack(
    [x1_grid.reshape(-1), x2_grid.reshape(-1)],
    dim=1,
)

with torch.no_grad():
    grid_logits = model(grid_points)
    grid_predictions = torch.argmax(grid_logits, dim=1)
    prediction_grid = grid_predictions.reshape(x1_grid.shape)

plt.figure(figsize=(8, 7))

plt.contourf(
    x1_grid.numpy(),
    x2_grid.numpy(),
    prediction_grid.numpy(),
    levels=[-0.5, 0.5, 1.5, 2.5],
    cmap="viridis",
    alpha=0.35,
)

plt.scatter(
    x_train[:, 0].numpy(),
    x_train[:, 1].numpy(),
    c=y_train.numpy(),
    cmap="viridis",
    edgecolors="white",
    label="Train Data",
)

plt.scatter(
    x_test[:, 0].numpy(),
    x_test[:, 1].numpy(),
    c=y_test.numpy(),
    cmap="viridis",
    marker="x",
    s=70,
    linewidths=2,
    label="Test Data",
)

plt.xlabel("x1")
plt.ylabel("x2")
plt.title("Mini-batch Training Decision Regions")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(output_dir / "21_decision_regions.png", dpi=150)
plt.show()
