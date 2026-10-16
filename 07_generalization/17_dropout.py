"""
17_dropout.py

Dropoutによる過学習対策の実験。

目的:
    1. Dropoutなしとありを同じ条件で学習する
    2. model.train()とmodel.eval()でのDropoutの動作を理解する
    3. Train LossとValidation Lossを比較する
    4. 損失と予測結果をPNGファイルに保存する

    Dropoutはニューラルネットワークの計算経路に挿入する。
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
# 3. ニューラルネットワーク
# -----------------------------------
class NeuralNetwork(nn.Module):
    def __init__(self, dropout_rate):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(1, 64),
            nn.Tanh(),
            nn.Dropout(p=dropout_rate), # Dropout
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Dropout(p=dropout_rate),  # Dropout
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x)


# -----------------------------------
# 4. 共通の初期パラメータ
# -----------------------------------
initial_model = NeuralNetwork(dropout_rate=0.0)
initial_state = {
    name: param.detach().clone()
    for name, param in initial_model.state_dict().items()
}

criterion = nn.MSELoss()
epochs = 5000
learning_rate = 0.01
dropout_rate = 0.2


# -----------------------------------
# 5. 学習関数
# -----------------------------------
def train_model(label, rate):
    # Dropoutで使う乱数も再現できるように固定する
    torch.manual_seed(0)

    model = NeuralNetwork(dropout_rate=rate)
    model.load_state_dict(initial_state)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    train_losses = []
    val_losses = []

    print(f"=== {label} ===")

    for epoch in range(epochs):
        # trainモードではDropoutが有効になる
        model.train()

        y_pred = model(x_train)
        train_loss = criterion(y_pred, y_train)

        optimizer.zero_grad()
        train_loss.backward()
        optimizer.step()

        # evalモードではDropoutが無効になる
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

    # 最終比較は両方ともDropoutを無効にして行う
    model.eval()
    with torch.no_grad():
        final_train_loss = criterion(model(x_train), y_train).item()
        final_val_loss = criterion(model(x_val), y_val).item()

    return (
        model,
        train_losses,
        val_losses,
        final_train_loss,
        final_val_loss,
    )


# -----------------------------------
# 6. Dropoutなし・ありを学習
# -----------------------------------
(
    model_without,
    train_without,
    val_without,
    final_train_without,
    final_val_without,
) = train_model("Dropoutなし", rate=0.0)

print()

(
    model_with,
    train_with,
    val_with,
    final_train_with,
    final_val_with,
) = train_model(f"Dropoutあり（p={dropout_rate}）", rate=dropout_rate)


# -----------------------------------
# 7. 評価結果
# -----------------------------------
print("\n=== 最終結果（evalモード） ===")
print(
    f"なし: Train={final_train_without:.6f} "
    f"Validation={final_val_without:.6f}"
)
print(
    f"あり: Train={final_train_with:.6f} "
    f"Validation={final_val_with:.6f}"
)


# -----------------------------------
# 8. 予測値
# -----------------------------------
x_plot = torch.linspace(-3, 3, 300).reshape(-1, 1)

model_without.eval()
model_with.eval()

with torch.no_grad():
    pred_without = model_without(x_plot)
    pred_with = model_with(x_plot)


# -----------------------------------
# 9. Lossのグラフ
# -----------------------------------
plt.figure(figsize=(10, 6))

plt.plot(
    val_without,
    label="Validation: No Dropout",
)
plt.plot(
    val_with,
    label=f"Validation: Dropout p={dropout_rate}",
)
plt.plot(
    train_without,
    label="Train: No Dropout",
    linestyle=":",
    alpha=0.7,
)
plt.plot(
    train_with,
    label=f"Train: Dropout p={dropout_rate}",
    linestyle=":",
    alpha=0.7,
)

plt.yscale("log")
plt.xlabel("Epoch")
plt.ylabel("Loss (MSE)")
plt.title("Effect of Dropout")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(output_dir / "17_loss.png", dpi=150)
plt.show()


# -----------------------------------
# 10. 予測結果のグラフ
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
    pred_without.squeeze().numpy(),
    label="No Dropout",
    linestyle=":",
)
plt.plot(
    x_np,
    pred_with.squeeze().numpy(),
    label=f"Dropout p={dropout_rate}",
    linestyle="--",
)

plt.xlabel("x")
plt.ylabel("y")
plt.title("Dropout - Prediction")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(output_dir / "17_prediction.png", dpi=150)
plt.show()
