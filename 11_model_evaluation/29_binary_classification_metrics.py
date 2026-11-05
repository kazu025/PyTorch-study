"""
29_binary_classification_metrics.py

クラス数に偏りがある二値分類で、複数の評価指標を確認する例。

目的:
    1. Accuracyだけでは分からない分類結果を確認する
    2. TP、TN、FP、FNを数える
    3. Precision、Recall、F1 Scoreを計算する
    4. 常にクラス0と予測する基準モデルと比較する
    5. 混同行列を可視化する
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

    def forward(self, x):
        return self.net(x)


def calculate_classification_metrics(predictions, targets):
    """二値分類の混同行列と評価指標を計算する。"""
    predictions = predictions.reshape(-1)
    targets = targets.reshape(-1)

    true_positive = ((predictions == 1) & (targets == 1)).sum().item()
    true_negative = ((predictions == 0) & (targets == 0)).sum().item()
    false_positive = ((predictions == 1) & (targets == 0)).sum().item()
    false_negative = ((predictions == 0) & (targets == 1)).sum().item()

    total = len(targets)
    accuracy = (true_positive + true_negative) / total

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


def evaluate_model(model, data_loader, criterion):
    """DataLoader内の全データについてLossと評価指標を計算する。"""
    model.eval()

    loss_sum = 0.0
    data_count = 0
    all_predictions = []
    all_targets = []

    with torch.no_grad():
        for batch_x, batch_y in data_loader:
            logits = model(batch_x)
            loss = criterion(logits, batch_y)

            probabilities = torch.sigmoid(logits)
            predictions = (probabilities >= 0.5).float()

            loss_sum += loss.item() * len(batch_x)
            data_count += len(batch_x)
            all_predictions.append(predictions)
            all_targets.append(batch_y)

    predictions = torch.cat(all_predictions, dim=0)
    targets = torch.cat(all_targets, dim=0)

    average_loss = loss_sum / data_count
    metrics = calculate_classification_metrics(predictions, targets)

    return average_loss, metrics


# -----------------------------------
# 4. モデルと学習条件
# -----------------------------------
model = BinaryClassifier()
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

epochs = 150

train_losses = []
test_losses = []
test_accuracies = []
test_f1_scores = []


# -----------------------------------
# 5. データの偏りを確認
# -----------------------------------
train_class0_count = (y_train == 0).sum().item()
train_class1_count = (y_train == 1).sum().item()
test_class0_count = (y_test == 0).sum().item()
test_class1_count = (y_test == 1).sum().item()

print("=== データ構成 ===")
print(f"全データ数         = {len(x)}")
print(f"クラス0            = {class0_count}")
print(f"クラス1            = {class1_count}")
print(f"学習 クラス0 / 1   = {train_class0_count} / {train_class1_count}")
print(f"テスト クラス0 / 1 = {test_class0_count} / {test_class1_count}")


# -----------------------------------
# 6. 常にクラス0と予測する場合
# -----------------------------------
baseline_predictions = torch.zeros_like(y_test)
baseline_metrics = calculate_classification_metrics(
    baseline_predictions,
    y_test,
)

print("\n=== 常にクラス0と予測 ===")
print(f"Accuracy  = {baseline_metrics['accuracy']:.2%}")
print(f"Precision = {baseline_metrics['precision']:.2%}")
print(f"Recall    = {baseline_metrics['recall']:.2%}")
print(f"F1 Score  = {baseline_metrics['f1_score']:.4f}")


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

    train_loss, _ = evaluate_model(
        model,
        train_loader,
        criterion,
    )
    test_loss, test_metrics = evaluate_model(
        model,
        test_loader,
        criterion,
    )

    train_losses.append(train_loss)
    test_losses.append(test_loss)
    test_accuracies.append(test_metrics["accuracy"])
    test_f1_scores.append(test_metrics["f1_score"])

    if epoch % 15 == 0 or epoch == epochs - 1:
        print(
            f"epoch={epoch:3d} "
            f"test_loss={test_loss:9.6f} "
            f"accuracy={test_metrics['accuracy']:6.2%} "
            f"f1={test_metrics['f1_score']:.4f}"
        )


# -----------------------------------
# 8. 最終評価
# -----------------------------------
_, train_metrics = evaluate_model(
    model,
    train_loader,
    criterion,
)
final_test_loss, test_metrics = evaluate_model(
    model,
    test_loader,
    criterion,
)

print("\n=== 最終評価 ===")
print(f"Train Accuracy = {train_metrics['accuracy']:.2%}")
print(f"Test Accuracy  = {test_metrics['accuracy']:.2%}")
print(f"Precision      = {test_metrics['precision']:.2%}")
print(f"Recall         = {test_metrics['recall']:.2%}")
print(f"F1 Score       = {test_metrics['f1_score']:.4f}")

print("\n=== 混同行列の内訳 ===")
print(f"True Negative  = {test_metrics['true_negative']}")
print(f"False Positive = {test_metrics['false_positive']}")
print(f"False Negative = {test_metrics['false_negative']}")
print(f"True Positive  = {test_metrics['true_positive']}")


# -----------------------------------
# 9. Lossと評価指標のグラフ
# -----------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].plot(train_losses, label="Train Loss")
axes[0].plot(test_losses, label="Test Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Binary Cross Entropy Loss")
axes[0].set_title("Binary Classification Loss")
axes[0].legend()
axes[0].grid(True)

axes[1].plot(test_accuracies, label="Test Accuracy")
axes[1].plot(test_f1_scores, label="Test F1 Score")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Score")
axes[1].set_ylim(0.0, 1.05)
axes[1].set_title("Accuracy and F1 Score")
axes[1].legend()
axes[1].grid(True)

fig.tight_layout()
fig.savefig(output_dir / "29_metrics.png", dpi=150)
plt.show()


# -----------------------------------
# 10. 混同行列を可視化
# -----------------------------------
confusion_matrix = torch.tensor(
    [
        [
            test_metrics["true_negative"],
            test_metrics["false_positive"],
        ],
        [
            test_metrics["false_negative"],
            test_metrics["true_positive"],
        ],
    ]
)

fig, axis = plt.subplots(figsize=(6, 5))
image = axis.imshow(confusion_matrix.numpy(), cmap="Blues")

for row in range(2):
    for column in range(2):
        axis.text(
            column,
            row,
            str(confusion_matrix[row, column].item()),
            ha="center",
            va="center",
            fontsize=16,
        )

axis.set_xticks([0, 1], labels=["Predicted 0", "Predicted 1"])
axis.set_yticks([0, 1], labels=["Actual 0", "Actual 1"])
axis.set_title("Confusion Matrix")
fig.colorbar(image, ax=axis)
fig.tight_layout()
fig.savefig(output_dir / "29_confusion_matrix.png", dpi=150)
plt.show()
