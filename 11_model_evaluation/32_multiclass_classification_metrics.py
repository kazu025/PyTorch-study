"""
32_multiclass_classification_metrics.py

3クラス分類で、クラスごとの評価指標と混同行列を確認する例。

目的:
    1. argmaxで最もスコアが高いクラスを予測する
    2. 3クラスの混同行列を作る
    3. クラスごとのPrecision、Recall、F1 Scoreを計算する
    4. 各クラスを同じ重みで平均するMacro平均を確認する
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
# 2. 個数が異なる3クラスのデータを作成
# -----------------------------------
class_counts = [300, 150, 50]
class_centers = [
    torch.tensor([-1.5, -1.0]),
    torch.tensor([1.5, -0.5]),
    torch.tensor([0.0, 1.5]),
]
standard_deviation = 1.0

feature_parts = []
target_parts = []

for class_id, (class_count, class_center) in enumerate(
    zip(class_counts, class_centers)
):
    class_features = (
        torch.randn(class_count, 2) * standard_deviation
        + class_center
    )
    class_targets = torch.full(
        (class_count,),
        class_id,
        dtype=torch.long,
    )

    feature_parts.append(class_features)
    target_parts.append(class_targets)

x = torch.cat(feature_parts, dim=0)
y = torch.cat(target_parts, dim=0)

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
# 3. 3クラス分類モデル
# -----------------------------------
class MulticlassClassifier(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(2, 16),
            nn.ReLU(),
            nn.Linear(16, 3),
        )

    def forward(self, features):
        return self.net(features)


def create_confusion_matrix(predictions, targets, class_count):
    """正解クラスを行、予測クラスを列とする混同行列を作る。"""
    confusion_matrix = torch.zeros(
        class_count,
        class_count,
        dtype=torch.int64,
    )

    for target, prediction in zip(targets, predictions):
        confusion_matrix[target, prediction] += 1

    return confusion_matrix


def calculate_class_metrics(confusion_matrix):
    """混同行列からクラスごとのPrecision、Recall、F1を計算する。"""
    class_metrics = []

    for class_id in range(len(confusion_matrix)):
        true_positive = confusion_matrix[class_id, class_id].item()
        predicted_positive = confusion_matrix[:, class_id].sum().item()
        actual_positive = confusion_matrix[class_id, :].sum().item()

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

        class_metrics.append(
            {
                "precision": precision,
                "recall": recall,
                "f1_score": f1_score,
                "data_count": actual_positive,
            }
        )

    return class_metrics


# -----------------------------------
# 4. モデルを学習
# -----------------------------------
model = MulticlassClassifier()
criterion = nn.CrossEntropyLoss()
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
# 5. テストデータを予測
# -----------------------------------
model.eval()

with torch.no_grad():
    test_logits = model(x_test)
    test_predictions = torch.argmax(test_logits, dim=1)


# -----------------------------------
# 6. 混同行列と評価指標を計算
# -----------------------------------
class_count = len(class_counts)
confusion_matrix = create_confusion_matrix(
    test_predictions,
    y_test,
    class_count,
)
class_metrics = calculate_class_metrics(confusion_matrix)

correct_count = (test_predictions == y_test).sum().item()
accuracy = correct_count / len(y_test)

macro_precision = sum(
    metrics["precision"] for metrics in class_metrics
) / class_count
macro_recall = sum(
    metrics["recall"] for metrics in class_metrics
) / class_count
macro_f1 = sum(
    metrics["f1_score"] for metrics in class_metrics
) / class_count

print("\n=== 混同行列 ===")
print("行が正解クラス、列が予測クラスです。")
print(confusion_matrix)

print("\n=== クラスごとの評価 ===")
print("Class  Count  Precision  Recall    F1")

for class_id, metrics in enumerate(class_metrics):
    print(
        f"{class_id:5d} "
        f"{metrics['data_count']:6d} "
        f"{metrics['precision']:10.2%} "
        f"{metrics['recall']:7.2%} "
        f"{metrics['f1_score']:7.4f}"
    )

print("\n=== 全体評価 ===")
print(f"Accuracy        = {accuracy:.2%}")
print(f"Macro Precision = {macro_precision:.2%}")
print(f"Macro Recall    = {macro_recall:.2%}")
print(f"Macro F1        = {macro_f1:.4f}")


# -----------------------------------
# 7. 混同行列を表示
# -----------------------------------
fig, axis = plt.subplots(figsize=(7, 6))
image = axis.imshow(confusion_matrix.numpy(), cmap="Blues")

for row in range(class_count):
    for column in range(class_count):
        axis.text(
            column,
            row,
            str(confusion_matrix[row, column].item()),
            ha="center",
            va="center",
            fontsize=14,
        )

axis.set_xticks(range(class_count), labels=["Class 0", "Class 1", "Class 2"])
axis.set_yticks(range(class_count), labels=["Class 0", "Class 1", "Class 2"])
axis.set_xlabel("Predicted Class")
axis.set_ylabel("Actual Class")
axis.set_title("Multiclass Confusion Matrix")
fig.colorbar(image, ax=axis)

fig.tight_layout()
fig.savefig(output_dir / "32_confusion_matrix.png", dpi=150)
plt.show()
