"""
22_custom_dataset.py

torch.utils.data.Datasetを継承し、自作Datasetを作る例。

目的:
    1. __init__でデータを受け取る
    2. __len__でデータ数を返す
    3. __getitem__で指定された1件を返す
    4. 自作DatasetをDataLoaderへ渡す
    5. 学習と評価の両方をミニバッチ単位で行う
"""

from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


# -----------------------------------
# 1. 乱数の固定と出力先
# -----------------------------------
torch.manual_seed(0)

output_dir = Path(__file__).resolve().parent


# -----------------------------------
# 2. 自作Dataset
# -----------------------------------
class ClassificationDataset(Dataset):
    """入力データと正解ラベルを組にして管理するDataset。"""

    def __init__(self, features, labels):
        if len(features) != len(labels):
            raise ValueError("入力データと正解ラベルの件数が一致していません。")

        self.features = features.float()
        self.labels = labels.long()

    def __len__(self):
        """Datasetに含まれるデータ数を返す。"""
        return len(self.features)

    def __getitem__(self, index):
        """indexで指定された入力と正解ラベルを1組返す。"""
        feature = self.features[index]
        label = self.labels[index]

        return feature, label


# -----------------------------------
# 3. 3クラスのデータを作成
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
# 4. DatasetとDataLoader
# -----------------------------------
train_dataset = ClassificationDataset(x_train, y_train)
test_dataset = ClassificationDataset(x_test, y_test)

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

epochs = 200

train_losses = []
test_losses = []
train_accuracies = []
test_accuracies = []


# -----------------------------------
# 7. Datasetの動作を確認
# -----------------------------------
first_feature, first_label = train_dataset[0]
first_batch_x, first_batch_y = next(iter(train_loader))

print("=== 自作Dataset ===")
print(f"Datasetのクラス = {type(train_dataset).__name__}")
print(f"学習データ数     = {len(train_dataset)}")
print(f"テストデータ数   = {len(test_dataset)}")
print(f"train_dataset[0] = ({first_feature}, {first_label})")
print(f"1件の入力shape   = {tuple(first_feature.shape)}")
print(f"1件のラベルshape = {tuple(first_label.shape)}")

print("\n=== DataLoaderがまとめた最初のBatch ===")
print(f"入力のshape      = {tuple(first_batch_x.shape)}")
print(f"正解のshape      = {tuple(first_batch_y.shape)}")
print(f"1エポックのBatch数 = {len(train_loader)}")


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

    if epoch % 20 == 0 or epoch == epochs - 1:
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
axes[0].set_ylabel("Cross Entropy Loss")
axes[0].set_title("Custom Dataset Loss")
axes[0].legend()
axes[0].grid(True)

axes[1].plot(train_accuracies, label="Train Accuracy")
axes[1].plot(test_accuracies, label="Test Accuracy")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy")
axes[1].set_ylim(0.0, 1.05)
axes[1].set_title("Custom Dataset Accuracy")
axes[1].legend()
axes[1].grid(True)

fig.tight_layout()
fig.savefig(output_dir / "22_metrics.png", dpi=150)
plt.show()
