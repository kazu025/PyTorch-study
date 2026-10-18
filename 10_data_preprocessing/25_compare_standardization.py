"""
25_compare_standardization.py

同じ条件で「標準化なし」と「標準化あり」を比較する例。

目的:
    1. 比較する条件をそろえる
    2. 変更点を標準化の有無だけにする
    3. 同じモデル初期値とミニバッチ順序で学習する
    4. Test LossとTest Accuracyの推移を比較する
"""

from copy import deepcopy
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
# 2. 比較に使用する共通データを作成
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

# x2だけ100倍し、特徴量ごとの尺度が異なる状態を作る
x[:, 1] = x[:, 1] * 100.0

permutation = torch.randperm(len(x))
x = x[permutation]
y = y[permutation]

train_size = int(len(x) * 0.8)

x_train_raw = x[:train_size]
y_train = y[:train_size]
x_test_raw = x[train_size:]
y_test = y[train_size:]


# -----------------------------------
# 3. 標準化したデータを作成
# -----------------------------------
train_mean = x_train_raw.mean(dim=0)
train_std = x_train_raw.std(dim=0, unbiased=False)

x_train_standardized = (x_train_raw - train_mean) / train_std
x_test_standardized = (x_test_raw - train_mean) / train_std


# -----------------------------------
# 4. 比較に使用する共通モデル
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
    return (predictions == targets).float().mean().item()


# 2つのモデルを完全に同じパラメータから開始するため保存する
initial_model = MulticlassClassifier()
initial_state = deepcopy(initial_model.state_dict())


# -----------------------------------
# 5. 共通条件でモデルを学習する関数
# -----------------------------------
def train_model(label, x_train, x_test):
    model = MulticlassClassifier()
    model.load_state_dict(initial_state)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    train_dataset = TensorDataset(x_train, y_train)

    # 2つの実験でミニバッチの並び順も同じにする
    loader_generator = torch.Generator().manual_seed(123)
    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True,
        generator=loader_generator,
    )

    epochs = 150

    train_losses = []
    test_losses = []
    train_accuracies = []
    test_accuracies = []

    print(f"\n=== {label} ===")

    for epoch in range(epochs):
        model.train()

        for batch_x, batch_y in train_loader:
            logits = model(batch_x)
            loss = criterion(logits, batch_y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()

        with torch.no_grad():
            train_logits = model(x_train)
            test_logits = model(x_test)

            train_loss = criterion(train_logits, y_train).item()
            test_loss = criterion(test_logits, y_test).item()

            train_accuracy = calculate_accuracy(train_logits, y_train)
            test_accuracy = calculate_accuracy(test_logits, y_test)

        train_losses.append(train_loss)
        test_losses.append(test_loss)
        train_accuracies.append(train_accuracy)
        test_accuracies.append(test_accuracy)

        if epoch % 30 == 0 or epoch == epochs - 1:
            print(
                f"epoch={epoch:3d} "
                f"train_loss={train_loss:9.6f} "
                f"test_loss={test_loss:9.6f} "
                f"test_acc={test_accuracy:6.2%}"
            )

    return {
        "label": label,
        "train_losses": train_losses,
        "test_losses": test_losses,
        "train_accuracies": train_accuracies,
        "test_accuracies": test_accuracies,
    }


# -----------------------------------
# 6. 標準化なし・ありを同じ条件で学習
# -----------------------------------
print("=== 比較条件 ===")
print(f"学習データ数       = {len(x_train_raw)}")
print(f"テストデータ数     = {len(x_test_raw)}")
print(f"標準化前の標準偏差 = {train_std}")
print("モデル初期値       = 同じ")
print("ミニバッチ順序     = 同じ")
print("Optimizer           = Adam")
print("Learning Rate       = 0.01")

raw_result = train_model(
    "標準化なし",
    x_train_raw,
    x_test_raw,
)

standardized_result = train_model(
    "標準化あり",
    x_train_standardized,
    x_test_standardized,
)


# -----------------------------------
# 7. 最終結果を比較
# -----------------------------------
print("\n=== 最終比較 ===")

for result in [raw_result, standardized_result]:
    print(
        f"{result['label']:7s} "
        f"Train Accuracy={result['train_accuracies'][-1]:6.2%} "
        f"Test Accuracy={result['test_accuracies'][-1]:6.2%} "
        f"Test Loss={result['test_losses'][-1]:.6f}"
    )


# -----------------------------------
# 8. Test LossとTest Accuracyを比較
# -----------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].plot(
    raw_result["test_losses"],
    label="Without Standardization",
)
axes[0].plot(
    standardized_result["test_losses"],
    label="With Standardization",
)
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Test Loss")
axes[0].set_title("Test Loss Comparison")
axes[0].legend()
axes[0].grid(True)

axes[1].plot(
    raw_result["test_accuracies"],
    label="Without Standardization",
)
axes[1].plot(
    standardized_result["test_accuracies"],
    label="With Standardization",
)
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Test Accuracy")
axes[1].set_ylim(0.0, 1.05)
axes[1].set_title("Test Accuracy Comparison")
axes[1].legend()
axes[1].grid(True)

fig.tight_layout()
fig.savefig(output_dir / "25_standardization_comparison.png", dpi=150)
plt.show()
