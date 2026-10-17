"""
20_multiclass_classification.py

2次元データを使った3クラス分類の基本。

目的:
    1. クラス数と同じ3個のLogitを出力する
    2. Softmaxで各クラスの確率を求める
    3. CrossEntropyLossで多クラス分類を学習する
    4. argmaxで最もLogitが大きいクラスを予測する
    5. Loss、Accuracy、決定領域を可視化する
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

# CrossEntropyLossの正解ラベルは、クラス番号を整数で指定する
y_class0 = torch.zeros(samples_per_class, dtype=torch.long)
y_class1 = torch.ones(samples_per_class, dtype=torch.long)
y_class2 = torch.full(
    (samples_per_class,),
    2,
    dtype=torch.long,
)

x = torch.cat([x_class0, x_class1, x_class2], dim=0)
y = torch.cat([y_class0, y_class1, y_class2], dim=0)

# 入力データと正解ラベルの対応を保ったまま並べ替える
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
# 3. 3クラス分類モデル
#    入力2 → 隠れ層16 → 出力3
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
        # クラス0、1、2に対応する3個のLogitを返す
        return self.net(x)


# -----------------------------------
# 4. Accuracyを計算する関数
# -----------------------------------
def calculate_accuracy(logits, targets):
    predictions = torch.argmax(logits, dim=1)
    is_correct = predictions == targets
    accuracy = is_correct.float().mean().item()

    return accuracy


# -----------------------------------
# 5. モデルと学習条件
# -----------------------------------
model = MulticlassClassifier()

# CrossEntropyLossはLogitから多クラス分類のLossを計算する
criterion = nn.CrossEntropyLoss()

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
    test_probabilities = torch.softmax(test_logits, dim=1)
    test_predictions = torch.argmax(test_logits, dim=1)

# 行が正解クラス、列が予測クラスの混同行列
confusion_matrix = torch.zeros(3, 3, dtype=torch.long)

for target, prediction in zip(y_test, test_predictions):
    confusion_matrix[target, prediction] += 1

print("\n=== 最終評価 ===")
print(f"Train Accuracy = {train_accuracies[-1]:.2%}")
print(f"Test  Accuracy = {test_accuracies[-1]:.2%}")

print("\n=== 混同行列 ===")
print("行: 正解クラス / 列: 予測クラス")
print(confusion_matrix)

print("\n=== テストデータ先頭5件 ===")

for index in range(5):
    probabilities = test_probabilities[index]

    print(
        f"正解={y_test[index].item()} "
        f"予測={test_predictions[index].item()} "
        f"確率={probabilities.tolist()}"
    )


# -----------------------------------
# 8. LossとAccuracyのグラフ
# -----------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].plot(train_losses, label="Train Loss")
axes[0].plot(test_losses, label="Test Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Cross Entropy Loss")
axes[0].set_title("Multiclass Classification Loss")
axes[0].legend()
axes[0].grid(True)

axes[1].plot(train_accuracies, label="Train Accuracy")
axes[1].plot(test_accuracies, label="Test Accuracy")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy")
axes[1].set_ylim(0.0, 1.05)
axes[1].set_title("Multiclass Classification Accuracy")
axes[1].legend()
axes[1].grid(True)

fig.tight_layout()
fig.savefig(output_dir / "20_metrics.png", dpi=150)
plt.show()


# -----------------------------------
# 9. 決定領域のグラフ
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
plt.title("Multiclass Classification Decision Regions")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(output_dir / "20_decision_regions.png", dpi=150)
plt.show()
