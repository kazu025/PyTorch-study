"""
33_k_fold_cross_validation.py

同じデータを5通りに分け、K分割交差検証を行う例。

目的:
    1. 1回のデータ分割だけでモデルを評価する問題を理解する
    2. データをK個のグループに分ける
    3. 検証に使うグループを入れ替えてK回学習する
    4. K回のAccuracyの平均と標準偏差を確認する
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
# 2. 二値分類データを作成
# -----------------------------------
samples_per_class = 150
standard_deviation = 1.0

x_class0 = (
    torch.randn(samples_per_class, 2) * standard_deviation
    + torch.tensor([-1.0, -1.0])
)
x_class1 = (
    torch.randn(samples_per_class, 2) * standard_deviation
    + torch.tensor([1.0, 1.0])
)

y_class0 = torch.zeros(samples_per_class, 1)
y_class1 = torch.ones(samples_per_class, 1)

x = torch.cat([x_class0, x_class1], dim=0)
y = torch.cat([y_class0, y_class1], dim=0)

# クラス0とクラス1が混ざるように並び替える。
permutation = torch.randperm(len(x))
x = x[permutation]
y = y[permutation]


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


def train_model(model, x_train, y_train, epochs):
    """渡された学習データを使ってモデルを学習する。"""
    train_dataset = TensorDataset(x_train, y_train)
    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True,
    )

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    for _ in range(epochs):
        model.train()

        for batch_x, batch_y in train_loader:
            logits = model(batch_x)
            loss = criterion(logits, batch_y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


def calculate_accuracy(model, features, targets):
    """学習済みモデルのAccuracyを計算する。"""
    model.eval()

    with torch.no_grad():
        logits = model(features)
        probabilities = torch.sigmoid(logits)
        predictions = (probabilities >= 0.5).float()

    return (predictions == targets).float().mean().item()


# -----------------------------------
# 4. データの番号を5個のグループに分割
# -----------------------------------
k_folds = 5
all_indices = torch.arange(len(x))
fold_indices = torch.tensor_split(all_indices, k_folds)

print("=== 各Foldのデータ数 ===")

for fold_number, indices in enumerate(fold_indices, start=1):
    print(f"Fold {fold_number} = {len(indices)}件")


# -----------------------------------
# 5. 検証用Foldを入れ替えて5回評価
# -----------------------------------
epochs = 100
fold_accuracies = []

print("\n=== 5-Fold Cross Validation ===")

for validation_fold in range(k_folds):
    validation_indices = fold_indices[validation_fold]

    training_indices = torch.cat(
        [
            fold_indices[fold]
            for fold in range(k_folds)
            if fold != validation_fold
        ]
    )

    x_train = x[training_indices]
    y_train = y[training_indices]
    x_validation = x[validation_indices]
    y_validation = y[validation_indices]

    # 各Foldを公平に評価するため、毎回新しいモデルを作る。
    model = BinaryClassifier()
    train_model(
        model,
        x_train,
        y_train,
        epochs,
    )

    validation_accuracy = calculate_accuracy(
        model,
        x_validation,
        y_validation,
    )
    fold_accuracies.append(validation_accuracy)

    print(
        f"Fold {validation_fold + 1}: "
        f"train={len(training_indices):3d} "
        f"validation={len(validation_indices):2d} "
        f"accuracy={validation_accuracy:.2%}"
    )


# -----------------------------------
# 6. 5回の結果を集計
# -----------------------------------
accuracy_tensor = torch.tensor(fold_accuracies)
mean_accuracy = accuracy_tensor.mean().item()
standard_deviation_accuracy = accuracy_tensor.std(
    unbiased=False
).item()

print("\n=== 交差検証の結果 ===")
print(f"Mean Accuracy = {mean_accuracy:.2%}")
print(f"Standard Deviation = {standard_deviation_accuracy:.2%}")


# -----------------------------------
# 7. FoldごとのAccuracyを表示
# -----------------------------------
fold_numbers = list(range(1, k_folds + 1))

fig, axis = plt.subplots(figsize=(8, 5))
axis.bar(fold_numbers, fold_accuracies, color="steelblue")
axis.axhline(
    mean_accuracy,
    color="red",
    linestyle="--",
    label=f"Mean = {mean_accuracy:.2%}",
)
axis.set_xticks(fold_numbers)
axis.set_xlabel("Validation Fold")
axis.set_ylabel("Accuracy")
axis.set_ylim(0.0, 1.0)
axis.set_title("5-Fold Cross Validation")
axis.grid(axis="y")
axis.legend()

fig.tight_layout()
fig.savefig(output_dir / "33_k_fold_accuracy.png", dpi=150)
plt.show()
