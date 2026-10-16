"""
16_weight_decay.py

Weight Decay（L2正則化）による過学習対策の実験。

目的:
    1. 正則化なしとWeight Decayありを同じ条件で学習する
    2. Train LossとValidation Lossを比較する
    3. パラメータを大きくしすぎない効果を確認する
    4. 損失と予測結果をPNGファイルに保存する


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
# 4. 共通の初期パラメータ
# -----------------------------------
# 比較する2つのモデルに同じ初期値を設定するために、
# 最初の重みとバイアス値を保存
initial_model = NeuralNetwork()
initial_state = {
    name: param.detach().clone()
    for name, param in initial_model.state_dict().items()
}

criterion = nn.MSELoss()
epochs = 5000
learning_rate = 0.01
weight_decay_value = 0.01


# -----------------------------------
# 5. 学習関数
# -----------------------------------
def train_model(label, weight_decay):
    model = NeuralNetwork()
    #保存した初期値を読み込む
    model.load_state_dict(initial_state)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    train_losses = []
    val_losses = []

    print(f"=== {label} ===")

    for epoch in range(epochs):
        model.train()

        y_pred = model(x_train)
        train_loss = criterion(y_pred, y_train)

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

    return model, train_losses, val_losses


# -----------------------------------
# 6. 正則化なし・ありを学習
# -----------------------------------
model_without, train_without, val_without = train_model(
    "Weight Decayなし",
    weight_decay=0.0,
)

print()

model_with, train_with, val_with = train_model(
    "Weight Decayあり",
    weight_decay=weight_decay_value,
)


# -----------------------------------
# 7. 評価結果
# -----------------------------------
print("\n=== 最終結果 ===")
print(
    f"なし: Train={train_without[-1]:.6f} "
    f"Validation={val_without[-1]:.6f}"
)
print(
    f"あり: Train={train_with[-1]:.6f} "
    f"Validation={val_with[-1]:.6f}"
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
    label="Validation: No Weight Decay",
)
plt.plot(
    val_with,
    label=f"Validation: Weight Decay = {weight_decay_value}",
)
plt.plot(
    train_without,
    label="Train: No Weight Decay",
    linestyle=":",
    alpha=0.7,
)
plt.plot(
    train_with,
    label=f"Train: Weight Decay = {weight_decay_value}",
    linestyle=":",
    alpha=0.7,
)

plt.yscale("log")
plt.xlabel("Epoch")
plt.ylabel("Loss (MSE)")
plt.title("Effect of Weight Decay")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(output_dir / "16_loss.png", dpi=150)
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
    label="No Weight Decay",
    linestyle=":",
)
plt.plot(
    x_np,
    pred_with.squeeze().numpy(),
    label=f"Weight Decay = {weight_decay_value}",
    linestyle="--",
)

plt.xlabel("x")
plt.ylabel("y")
plt.title("Weight Decay - Prediction")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(output_dir / "16_prediction.png", dpi=150)
plt.show()
