"""
30_classification_threshold.py

二値分類の判定しきい値を変え、PrecisionとRecallの変化を確認する例。

目的:
    1. sigmoidでlogitを確率へ変換する
    2. 確率をクラスに変換するしきい値の役割を理解する
    3. しきい値を下げるとRecallが上がりやすいことを確認する
    4. しきい値を上げるとPrecisionが上がりやすいことを確認する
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
# 2. クラス数に偏りがあるデータを作成
# -----------------------------------
class0_count = 400
class1_count = 100
standard_deviation = 0.8

x_class0 = (
    torch.randn(class0_count, 2) * standard_deviation
    + torch.tensor([-0.5, -0.5])
)
x_class1 = (
    torch.randn(class1_count, 2) * standard_deviation
    + torch.tensor([1.0, 1.0])
)

y_class0 = torch.zeros(class0_count, 1)
y_class1 = torch.ones(class1_count, 1)

x = torch.cat([x_class0, x_class1], dim=0)
y = torch.cat([y_class0, y_class1], dim=0)

permutation = torch.randperm(len(x))
x = x[permutation]
y = y[permutation]

train_size = int(len(x) * 0.8)
x_train = x[:train_size]
y_train = y[:train_size]
x_test = x[train_size:]
y_test = y[train_size:]

train_dataset = TensorDataset(x_train, y_train)
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
)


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


def calculate_metrics(probabilities, targets, threshold):
    """確率を指定されたしきい値で分類し、評価指標を計算する。"""
    predictions = (probabilities >= threshold).float().reshape(-1)
    targets = targets.reshape(-1)

    true_positive = ((predictions == 1) & (targets == 1)).sum().item()
    true_negative = ((predictions == 0) & (targets == 0)).sum().item()
    false_positive = ((predictions == 1) & (targets == 0)).sum().item()
    false_negative = ((predictions == 0) & (targets == 1)).sum().item()

    accuracy = (true_positive + true_negative) / len(targets)

    predicted_positive = true_positive + false_positive
    actual_positive = true_positive + false_negative

    precision = (
        true_positive / predicted_positive
        if predicted_positive > 0
        else 0.0
    )
    recall = (
        true_positive / actual_positive
        if actual_positive > 0
        else 0.0
    )
    f1_score = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )

    return {
        "true_positive": true_positive,
        "true_negative": true_negative,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
    }


# -----------------------------------
# 4. モデルを学習
# -----------------------------------
model = BinaryClassifier()
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

epochs = 150

print("=== 学習開始 ===")

for epoch in range(epochs):
    model.train()
    epoch_loss_sum = 0.0
    data_count = 0

    for batch_x, batch_y in train_loader:
        logits = model(batch_x)
        loss = criterion(logits, batch_y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss_sum += loss.item() * len(batch_x)
        data_count += len(batch_x)

    average_loss = epoch_loss_sum / data_count

    if epoch % 15 == 0 or epoch == epochs - 1:
        print(f"epoch={epoch:3d} loss={average_loss:9.6f}")


# -----------------------------------
# 5. テストデータの予測確率を取得
# -----------------------------------
model.eval()

with torch.no_grad():
    test_logits = model(x_test)
    test_probabilities = torch.sigmoid(test_logits)

print("\n=== 予測値の例 ===")
print("logit、確率、正解ラベルの順に表示します。")

for index in range(5):
    print(
        f"logit={test_logits[index].item():8.4f} "
        f"probability={test_probabilities[index].item():6.2%} "
        f"target={int(y_test[index].item())}"
    )


# -----------------------------------
# 6. 代表的なしきい値を比較
# -----------------------------------
comparison_thresholds = [0.3, 0.5, 0.7]

print("\n=== しきい値による評価結果の違い ===")
print("Threshold  Accuracy  Precision  Recall    F1     FP  FN")

for threshold in comparison_thresholds:
    metrics = calculate_metrics(
        test_probabilities,
        y_test,
        threshold,
    )

    print(
        f"{threshold:9.1f} "
        f"{metrics['accuracy']:9.2%} "
        f"{metrics['precision']:10.2%} "
        f"{metrics['recall']:7.2%} "
        f"{metrics['f1_score']:7.4f} "
        f"{metrics['false_positive']:3d} "
        f"{metrics['false_negative']:3d}"
    )


# -----------------------------------
# 7. 0.1から0.9までの変化をグラフ化
# -----------------------------------
thresholds = [value / 10 for value in range(1, 10)]
accuracies = []
precisions = []
recalls = []
f1_scores = []

for threshold in thresholds:
    metrics = calculate_metrics(
        test_probabilities,
        y_test,
        threshold,
    )
    accuracies.append(metrics["accuracy"])
    precisions.append(metrics["precision"])
    recalls.append(metrics["recall"])
    f1_scores.append(metrics["f1_score"])

fig, axis = plt.subplots(figsize=(9, 6))
axis.plot(thresholds, accuracies, marker="o", label="Accuracy")
axis.plot(thresholds, precisions, marker="o", label="Precision")
axis.plot(thresholds, recalls, marker="o", label="Recall")
axis.plot(thresholds, f1_scores, marker="o", label="F1 Score")
axis.axvline(0.5, color="gray", linestyle="--", label="Threshold 0.5")
axis.set_xlabel("Classification Threshold")
axis.set_ylabel("Score")
axis.set_ylim(0.0, 1.05)
axis.set_title("Metrics for Different Classification Thresholds")
axis.grid(True)
axis.legend()

fig.tight_layout()
fig.savefig(output_dir / "30_threshold_metrics.png", dpi=150)
plt.show()
