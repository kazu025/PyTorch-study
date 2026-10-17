"""
18_model_capacity.py

モデル容量と過学習の関係を確認する実験。

目的:
    1. 小さいモデルと大きいモデルを同じデータで学習する
    2. 各モデルのパラメータ数を確認する
    3. Train LossとValidation Lossを比較する
    4. モデルが複雑すぎる場合の過学習を確認する
    5. 損失と予測結果をPNGファイルに保存する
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
# 2. データの作成
#    y = sin(x) + noise
# -----------------------------------
x_train = torch.linspace(-3, 3, 12).reshape(-1, 1)
noise = torch.randn_like(x_train) * 0.4
y_train = torch.sin(x_train) + noise

# 検証データはノイズを含まない
x_val = torch.linspace(-3, 3, 100).reshape(-1, 1)
y_val = torch.sin(x_val)


# -----------------------------------
# 3. 小さいニューラルネットワーク
#    1 → 2 → 1
# -----------------------------------
class SmallNetwork(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(1, 2),
            nn.Tanh(),
            nn.Linear(2, 1),
        )

    def forward(self, x):
        return self.net(x)


# -----------------------------------
# 4. 大きいニューラルネットワーク
#    1 → 64 → 64 → 1
# -----------------------------------
class LargeNetwork(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(1, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x)


# -----------------------------------
# 5. 共通の学習条件
# -----------------------------------
criterion = nn.MSELoss()
epochs = 5000
learning_rate = 0.01


def count_parameters(model):
    """学習対象となるパラメータ数を返す。"""
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


# -----------------------------------
# 6. 学習関数
# -----------------------------------
def train_model(model_class, label):
    # 各モデルの初期化と学習を再現できるように固定する
    torch.manual_seed(0)

    model = model_class()
    parameter_count = count_parameters(model)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    train_losses = []
    val_losses = []

    print(f"=== {label} ===")
    print(f"パラメータ数 = {parameter_count}")

    for epoch in range(epochs):
        model.train()

        y_pred = model(x_train)
        train_loss = criterion(y_pred, y_train)
        print(f"=== train_loss : {train_loss}")
        optimizer.zero_grad()
        train_loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_pred = model(x_val)
            val_loss = criterion(val_pred, y_val)

        train_losses.append(train_loss.item())
        val_losses.append(val_loss.item())

        if epoch % 500 == 0 or epoch == epochs - 1:
            print(
                f"epoch={epoch:4d} "
                f"train={train_loss.item():10.6f} "
                f"val={val_loss.item():10.6f}"
            )

    model.eval()
    with torch.no_grad():
        final_train_loss = criterion(model(x_train), y_train).item()
        final_val_loss = criterion(model(x_val), y_val).item()

    return (
        model,
        parameter_count,
        train_losses,
        val_losses,
        final_train_loss,
        final_val_loss,
    )


# -----------------------------------
# 7. 小さいモデル・大きいモデルを学習
# -----------------------------------
(
    small_model,
    small_parameter_count,
    small_train_losses,
    small_val_losses,
    small_final_train,
    small_final_val,
) = train_model(SmallNetwork, "小さいモデル: 1 → 2 → 1")

print()

(
    large_model,
    large_parameter_count,
    large_train_losses,
    large_val_losses,
    large_final_train,
    large_final_val,
) = train_model(LargeNetwork, "大きいモデル: 1 → 64 → 64 → 1")


# -----------------------------------
# 8. 評価結果
# -----------------------------------
print("\n=== 最終結果 ===")
print(
    f"小さいモデル: parameters={small_parameter_count} "
    f"Train={small_final_train:.6f} "
    f"Validation={small_final_val:.6f}"
)
print(
    f"大きいモデル: parameters={large_parameter_count} "
    f"Train={large_final_train:.6f} "
    f"Validation={large_final_val:.6f}"
)


# -----------------------------------
# 9. 予測値
# -----------------------------------
x_plot = torch.linspace(-3, 3, 300).reshape(-1, 1)

small_model.eval()
large_model.eval()

with torch.no_grad():
    small_pred = small_model(x_plot)
    large_pred = large_model(x_plot)


# -----------------------------------
# 10. Lossのグラフ
# -----------------------------------
plt.figure(figsize=(10, 6))

plt.plot(
    small_val_losses,
    label="Validation: Small Model",
)
plt.plot(
    large_val_losses,
    label="Validation: Large Model",
)
plt.plot(
    small_train_losses,
    label="Train: Small Model",
    linestyle=":",
    alpha=0.7,
)
plt.plot(
    large_train_losses,
    label="Train: Large Model",
    linestyle=":",
    alpha=0.7,
)

plt.yscale("log")
plt.xlabel("Epoch")
plt.ylabel("Loss (MSE)")
plt.title("Effect of Model Capacity")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(output_dir / "18_loss.png", dpi=150)
plt.show()


# -----------------------------------
# 11. 予測結果のグラフ
# -----------------------------------
plt.figure(figsize=(10, 6))

x_np = x_plot.squeeze().numpy()

plt.plot(
    x_np,
    torch.sin(x_plot).squeeze().numpy(),
    label="True: sin(x)",
    linewidth=2,
)
plt.scatter(
    x_train.squeeze().numpy(),
    y_train.squeeze().numpy(),
    label="Training Data",
    s=40,
)
plt.plot(
    x_np,
    small_pred.squeeze().numpy(),
    label=f"Small Model ({small_parameter_count} parameters)",
    linestyle="--",
)
plt.plot(
    x_np,
    large_pred.squeeze().numpy(),
    label=f"Large Model ({large_parameter_count} parameters)",
    linestyle=":",
)

plt.xlabel("x")
plt.ylabel("y")
plt.title("Model Capacity - Prediction")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(output_dir / "18_prediction.png", dpi=150)
plt.show()
