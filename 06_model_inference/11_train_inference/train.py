"""
train.py

ニューラルネットワークの学習

目的:
    1. y = x^2 を学習する
    2. 誤差を小さくするように重みを更新する
    3. 学習済みパラメータをmodel.pthに保存する
"""

from pathlib import Path

import torch
import torch.nn as nn

from model import NeuralNetwork


# -----------------------------------
# 1. 学習データ
# -----------------------------------
torch.manual_seed(0)

x = torch.linspace(-2, 2, 100).reshape(-1, 1)
y = x**2


# -----------------------------------
# 2. モデルの作成
# -----------------------------------
model = NeuralNetwork()

# 損失関数
criterion = nn.MSELoss()

# オプティマイザ
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01
)

epochs = 2000


# -----------------------------------
# 3. 学習
# -----------------------------------
print("=== 学習開始 ===")

model.train()

for epoch in range(epochs):

    # 順伝播
    y_pred = model(x)

    # 損失
    loss = criterion(y_pred, y)

    # 勾配初期化
    optimizer.zero_grad()

    # 逆伝播
    loss.backward()

    # パラメータ更新
    optimizer.step()

    if epoch % 200 == 0 or epoch == epochs - 1:
        print(
            f"epoch={epoch:4d} "
            f"loss={loss.item():10.6f}"
        )


# -----------------------------------
# 4. 学習済みモデルの保存
# -----------------------------------
save_path = Path(__file__).resolve().parent / "model.pth"

torch.save(
    model.state_dict(),
    save_path
)

print("\n=== 学習完了 ===")
print(f"保存先: {save_path}")