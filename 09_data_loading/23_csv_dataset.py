"""
23_csv_dataset.py

CSVファイルを自作Datasetで読み込み、分類モデルを学習する例。

目的:
    1. csv.DictReaderで列名を使ってCSVを読み込む
    2. 読み込んだ値をTensorへ変換する
    3. random_splitで学習用とテスト用に分割する
    4. Dataset、DataLoader、モデルをつなげる
    5. 学習と評価をミニバッチ単位で行う
"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, random_split


# -----------------------------------
# 1. 乱数の固定とファイルの場所
# -----------------------------------
torch.manual_seed(0)

output_dir = Path(__file__).resolve().parent
csv_path = output_dir / "data" / "23_classification_data.csv"


# -----------------------------------
# 2. CSVを読み込む自作Dataset
# -----------------------------------
class CsvClassificationDataset(Dataset):
    """CSVから2個の特徴量と正解ラベルを読み込むDataset。"""

    def __init__(self, file_path):
        features = []
        labels = []

        with open(file_path, newline="", encoding="utf-8") as csv_file:
            reader = csv.DictReader(csv_file)

            for row in reader:
                features.append(
                    [
                        float(row["x1"]),
                        float(row["x2"]),
                    ]
                )
                labels.append(int(row["label"]))

        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):
        return self.features[index], self.labels[index]


# -----------------------------------
# 3. Datasetを分割してDataLoaderを作る
# -----------------------------------
dataset = CsvClassificationDataset(csv_path)

train_size = int(len(dataset) * 0.8)
test_size = len(dataset) - train_size

split_generator = torch.Generator().manual_seed(0)

train_dataset, test_dataset = random_split(
    dataset,
    [train_size, test_size],
    generator=split_generator,
)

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
# 5. モデルと学習条件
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
# 6. 読み込んだデータを確認
# -----------------------------------
first_feature, first_label = dataset[0]

print("=== CSV Dataset ===")
print(f"CSVファイル      = {csv_path}")
print(f"CSV全データ数    = {len(dataset)}")
print(f"学習データ数     = {len(train_dataset)}")
print(f"テストデータ数   = {len(test_dataset)}")
print(f"最初の入力       = {first_feature}")
print(f"最初の正解ラベル = {first_label}")
print(f"1エポックのBatch数 = {len(train_loader)}")


# -----------------------------------
# 7. ミニバッチ学習と評価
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
axes[0].set_title("CSV Dataset Loss")
axes[0].legend()
axes[0].grid(True)

axes[1].plot(train_accuracies, label="Train Accuracy")
axes[1].plot(test_accuracies, label="Test Accuracy")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy")
axes[1].set_ylim(0.0, 1.05)
axes[1].set_title("CSV Dataset Accuracy")
axes[1].legend()
axes[1].grid(True)

fig.tight_layout()
fig.savefig(output_dir / "23_metrics.png", dpi=150)
plt.show()
