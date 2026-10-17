"""
19_binary_classification.py

2次元データを使った二値分類の基本。

目的:
    1. 回帰と分類の出力の違いを理解する
    2. LogitをSigmoidで確率へ変換する
    3. BCEWithLogitsLossで二値分類を学習する
    4. 確率0.5を境界としてクラスを予測する
    5. Loss、Accuracy、決定境界を可視化する
"""

from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn


# -----------------------------------
# 1. 乱数の固定と出力先
# -----------------------------------
torch.manual_seed(0)

output_dir = Path(__file__).resolve().parent


# -----------------------------------
# 2. 2クラスのデータを作成
# -----------------------------------
samples_per_class = 100

# クラス0は(-1, -1)付近、クラス1は(1, 1)付近に分布する
x_class0 = torch.randn(samples_per_class, 2) * 0.6 + torch.tensor([-1.0, -1.0])
x_class1 = torch.randn(samples_per_class, 2) * 0.6 + torch.tensor([1.0, 1.0])

y_class0 = torch.zeros(samples_per_class, 1)
y_class1 = torch.ones(samples_per_class, 1)

x = torch.cat([x_class0, x_class1], dim=0)
y = torch.cat([y_class0, y_class1], dim=0)

# クラス順に並んだデータをランダムに並べ替える
permutation = torch.randperm(len(x))
x = x[permutation]
y = y[permutation]

# 80%を学習、20%をテストに使用する
train_size = int(len(x) * 0.8)

x_train = x[:train_size]
y_train = y[:train_size]
x_test = x[train_size:]
y_test = y[train_size:]


# -----------------------------------
# 3. 二値分類モデル
#    入力2 → 隠れ層8 → 出力1
# -----------------------------------
class BinaryClassifier(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(2, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
        )

    def forward(self, x):
        # Sigmoidを通す前の値（Logit）を返す
        return self.net(x)


# -----------------------------------
# 4. Accuracyを計算する関数
# -----------------------------------
def calculate_accuracy(logits, targets):
    probabilities = torch.sigmoid(logits)
    predictions = (probabilities >= 0.5).float()

    return (predictions == targets).float().mean().item()


# -----------------------------------
# 5. モデルと学習条件
# -----------------------------------
model = BinaryClassifier()

# BCEWithLogitsLossはSigmoidと二値交差エントロピーをまとめて計算する
criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.05,
)

epochs = 1000

train_losses = []
test_losses = []
train_accuracies = []
test_accuracies = []


# -----------------------------------
# 6. 学習ループ
# -----------------------------------
print("=== データ ===")
print(f"全データ数   = {len(x)}")
print(f"学習データ数 = {len(x_train)}")
print(f"テストデータ数 = {len(x_test)}")

print("\n=== 学習開始 ===")

for epoch in range(epochs):
    model.train()

    train_logits = model(x_train)
    loss = criterion(train_logits, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # 更新後の同じモデルで学習・テストデータを評価する
    model.eval()

    with torch.no_grad():
        train_logits = model(x_train)
        test_logits = model(x_test)

        train_loss = criterion(train_logits, y_train)
        test_loss = criterion(test_logits, y_test)

        train_accuracy = calculate_accuracy(train_logits, y_train)
        test_accuracy = calculate_accuracy(test_logits, y_test)

    train_losses.append(train_loss.item())
    test_losses.append(test_loss.item())
    train_accuracies.append(train_accuracy)
    test_accuracies.append(test_accuracy)

    if epoch % 100 == 0 or epoch == epochs - 1:
        print(
            f"epoch={epoch:4d} "
            f"train_loss={train_loss.item():9.6f} "
            f"test_loss={test_loss.item():9.6f} "
            f"test_acc={test_accuracy:6.2%}"
        )


# -----------------------------------
# 7. 最終評価
# -----------------------------------
model.eval()

with torch.no_grad():
    test_logits = model(x_test)
    test_probabilities = torch.sigmoid(test_logits)
    test_predictions = (test_probabilities >= 0.5).float()

true_negative = ((test_predictions == 0) & (y_test == 0)).sum().item()
false_positive = ((test_predictions == 1) & (y_test == 0)).sum().item()
false_negative = ((test_predictions == 0) & (y_test == 1)).sum().item()
true_positive = ((test_predictions == 1) & (y_test == 1)).sum().item()

print("\n=== 最終評価 ===")
print(f"Train Accuracy = {train_accuracies[-1]:.2%}")
print(f"Test  Accuracy = {test_accuracies[-1]:.2%}")
print("\n=== テストデータの分類結果 ===")
print(f"True Negative  = {true_negative}")
print(f"False Positive = {false_positive}")
print(f"False Negative = {false_negative}")
print(f"True Positive  = {true_positive}")


# -----------------------------------
# 8. LossとAccuracyのグラフ
# -----------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].plot(train_losses, label="Train Loss")
axes[0].plot(test_losses, label="Test Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("BCE Loss")
axes[0].set_title("Binary Classification Loss")
axes[0].legend()
axes[0].grid(True)

axes[1].plot(train_accuracies, label="Train Accuracy")
axes[1].plot(test_accuracies, label="Test Accuracy")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy")
axes[1].set_ylim(0.0, 1.05)
axes[1].set_title("Binary Classification Accuracy")
axes[1].legend()
axes[1].grid(True)

fig.tight_layout()
fig.savefig(output_dir / "19_metrics.png", dpi=150)
plt.show()


# -----------------------------------
# 9. 決定境界のグラフ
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
    grid_probabilities = torch.sigmoid(model(grid_points))
    probability_grid = grid_probabilities.reshape(x1_grid.shape)

plt.figure(figsize=(8, 7))

plt.contourf(
    x1_grid.numpy(),
    x2_grid.numpy(),
    probability_grid.numpy(),
    levels=20,
    cmap="coolwarm",
    alpha=0.45,
)

plt.contour(
    x1_grid.numpy(),
    x2_grid.numpy(),
    probability_grid.numpy(),
    levels=[0.5],
    colors="black",
    linewidths=2,
)

plt.scatter(
    x_train[:, 0].numpy(),
    x_train[:, 1].numpy(),
    c=y_train.squeeze().numpy(),
    cmap="coolwarm",
    edgecolors="white",
    label="Train Data",
)

plt.scatter(
    x_test[:, 0].numpy(),
    x_test[:, 1].numpy(),
    c=y_test.squeeze().numpy(),
    cmap="coolwarm",
    marker="x",
    s=70,
    linewidths=2,
    label="Test Data",
)

plt.xlabel("x1")
plt.ylabel("x2")
plt.title("Binary Classification Decision Boundary")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(output_dir / "19_decision_boundary.png", dpi=150)
plt.show()
