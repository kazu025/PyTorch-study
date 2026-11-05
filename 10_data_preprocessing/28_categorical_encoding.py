"""
28_categorical_encoding.py

カテゴリ特徴量をOne-hot表現へ変換し、数値特徴量と一緒に学習する例。

目的:
    1. カテゴリ名をカテゴリ番号で管理する
    2. one_hotでカテゴリ番号をOne-hot表現へ変換する
    3. 数値特徴量とOne-hot特徴量を結合する
    4. 4個の特徴量を使って二値分類する
"""

from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


# -----------------------------------
# 1. 乱数の固定と出力先
# -----------------------------------
torch.manual_seed(0)
# 
output_dir = Path(__file__).resolve().parent


# -----------------------------------
# 2. 数値特徴量とカテゴリ特徴量を作成
# -----------------------------------
# 数値特徴量とカテゴリ特徴量から
# 二値分類用のサンプルデータ300件を作成
# -----------------------------------
sample_count = 300

category_names = ["category_A", "category_B", "category_C"]
category_count = len(category_names)

# 各データが所属するカテゴリ番号：0、1、2
category_ids = torch.randint(
    low=0,
    high=category_count,
    size=(sample_count,),
)

# 各データが持つ1個の数値特徴量
numerical_feature = torch.randn(sample_count, 1)

# カテゴリごとに正解ラベルへ異なる影響を与える
category_effects = torch.tensor([-1.0, 0.0, 1.0])
selected_effects = category_effects[category_ids].reshape(-1, 1)

noise = torch.randn(sample_count, 1) * 0.4
scores = numerical_feature + selected_effects + noise

# scoreが0以上ならクラス1、0未満ならクラス0
y = (scores >= 0.0).float()


# -----------------------------------
# 3. カテゴリをOne-hot表現へ変換
# -----------------------------------
category_one_hot = F.one_hot(
    category_ids,
    num_classes=category_count,
).float()

# 数値特徴量1個とOne-hot特徴量3個を横方向に結合
x = torch.cat(
    [numerical_feature, category_one_hot],
    dim=1,
)


# -----------------------------------
# 4. 学習用とテスト用に分割
# -----------------------------------
permutation = torch.randperm(len(x))
x = x[permutation]
y = y[permutation]
category_ids = category_ids[permutation]

train_size = int(len(x) * 0.8)

x_train = x[:train_size]
y_train = y[:train_size]
x_test = x[train_size:]
y_test = y[train_size:]

train_dataset = TensorDataset(x_train, y_train)
test_dataset = TensorDataset(x_test, y_test)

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
# 5. 二値分類モデル
# -----------------------------------
class BinaryClassifier(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(4, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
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

            probabilities = torch.sigmoid(logits)
            predictions = (probabilities >= 0.5).float()

            correct_count += (predictions == batch_y).sum().item()
            data_count += len(batch_x)

    average_loss = loss_sum / data_count
    accuracy = correct_count / data_count

    return average_loss, accuracy

# -----------------------------------
# 6. モデルと学習条件
# -----------------------------------
model = BinaryClassifier()
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

epochs = 150

train_losses = []
test_losses = []
train_accuracies = []
test_accuracies = []


# -----------------------------------
# 7. One-hot変換を確認
# -----------------------------------
print("=== One-hot Encoding ===")

for index, category_name in enumerate(category_names):
    example_id = torch.tensor(index)
    example_one_hot = F.one_hot(
        example_id,
        num_classes=category_count,
    )
    print(
        f"{category_name}: "
        f"id={index} one_hot={example_one_hot.tolist()}"
    )

print("\n=== モデルへ入力するデータ ===")
print(f"数値特徴量のshape   = {tuple(numerical_feature.shape)}")
print(f"One-hotのshape     = {tuple(category_one_hot.shape)}")
print(f"結合後の入力shape = {tuple(x.shape)}")
print(f"最初の入力         = {x[0]}")
print(f"最初の正解ラベル   = {y[0]}")
print(f"学習データ数       = {len(train_dataset)}")
print(f"テストデータ数     = {len(test_dataset)}")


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
# 10. LossとAccuracyのグラフ
# -----------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].plot(train_losses, label="Train Loss")
axes[0].plot(test_losses, label="Test Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Binary Cross Entropy Loss")
axes[0].set_title("One-hot Encoding Loss")
axes[0].legend()
axes[0].grid(True)

axes[1].plot(train_accuracies, label="Train Accuracy")
axes[1].plot(test_accuracies, label="Test Accuracy")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy")
axes[1].set_ylim(0.0, 1.05)
axes[1].set_title("One-hot Encoding Accuracy")
axes[1].legend()
axes[1].grid(True)

fig.tight_layout()
fig.savefig(output_dir / "28_metrics.png", dpi=150)
plt.show()
