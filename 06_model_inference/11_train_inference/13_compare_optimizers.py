"""
13_compare_optimizers.py

SGDとAdamの学習性能比較

目的:
    1. 同じニューラルネットワークを使用する
    2. SGDとAdamで学習する
    3. Lossの変化を比較する
    4. 学習後の予測結果を比較する
"""

import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from model import NeuralNetwork


# -----------------------------------
# 1. 学習データ
# -----------------------------------
torch.manual_seed(0)

x = torch.linspace(-2, 2, 100).reshape(-1, 1)
y = x**2

epochs = 2000
learning_rate = 0.01


# -----------------------------------
# 2. 初期状態を揃える
# -----------------------------------
initial_model = NeuralNetwork()
# 初期パラメータ(重み・バイアス)を保存
initial_state = {
    name: param.clone()
    for name, param in initial_model.state_dict().items()
}


# -----------------------------------
# 3. 学習関数
# -----------------------------------
def train_model(optimizer_type):

    model = NeuralNetwork()

    # 同じ初期パラメータを設定
    model.load_state_dict(initial_state)

    criterion = nn.MSELoss()

    if optimizer_type == "SGD":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=learning_rate
        )

    elif optimizer_type == "Adam":
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=learning_rate
        )

    else:
        raise ValueError("Unknown optimizer")

    losses = []

    model.train()

    for epoch in range(epochs):

        y_pred = model(x)

        loss = criterion(y_pred, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(loss.item())

    model.eval()

    return model, losses


# -----------------------------------
# 4. SGDとAdamで学習
# -----------------------------------
print("=== SGD学習 ===")
model_sgd, loss_sgd = train_model("SGD")

print("=== Adam学習 ===")
model_adam, loss_adam = train_model("Adam")


# -----------------------------------
# 5. Loss比較
# -----------------------------------
print("\n=== 最終Loss ===")
print(f"SGD  = {loss_sgd[-1]:.6f}")
print(f"Adam = {loss_adam[-1]:.6f}")


# -----------------------------------
# 6. 予測結果
# -----------------------------------
x_plot = torch.linspace(-2, 2, 200).reshape(-1, 1)

with torch.no_grad():
    y_sgd = model_sgd(x_plot)
    y_adam = model_adam(x_plot)

y_true = x_plot**2


# -----------------------------------
# 7. Loss推移を表示
# -----------------------------------
plt.figure(figsize=(10, 6))

plt.plot(
    loss_sgd,
    label="SGD"
)

plt.plot(
    loss_adam,
    label="Adam"
)

plt.yscale("log")

plt.xlabel("Epoch")
plt.ylabel("Loss (MSE)")
plt.title("SGD vs Adam - Training Loss")

plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()


# -----------------------------------
# 8. 予測結果を比較
# -----------------------------------
plt.figure(figsize=(10, 6))

plt.plot(
    x_plot.squeeze().numpy(),
    y_true.squeeze().numpy(),
    label="True: y=x^2",
    linewidth=2
)

plt.plot(
    x_plot.squeeze().numpy(),
    y_sgd.squeeze().numpy(),
    label="SGD",
    linestyle="--"
)

plt.plot(
    x_plot.squeeze().numpy(),
    y_adam.squeeze().numpy(),
    label="Adam",
    linestyle=":"
)

plt.xlabel("x")
plt.ylabel("y")

plt.title("SGD vs Adam - Prediction")

plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()