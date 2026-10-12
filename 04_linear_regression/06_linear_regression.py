"""
06_linear_regression.py

PyTorchによる線形回帰

目的:
    1. 学習用データを用意する
    2. 直線 y = wx + b を定義する
    3. 誤差を計算する
    4. 自動微分と勾配降下法でw,bを更新する
"""

import torch

# -----------------------------------
# 1. 学習データ
#    正解は y = 2x + 1
# -----------------------------------
x = torch.tensor([0., 1., 2., 3., 4.])
y = torch.tensor([1., 3., 5., 7., 9.])

# -----------------------------------
# 2. 学習するパラメータ
# -----------------------------------
w = torch.tensor(0.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)

# -----------------------------------
# 3. オプティマイザ
# -----------------------------------
optimizer = torch.optim.SGD(
    [w, b],
    lr=0.05
)

epochs = 500

print("=== 線形回帰の学習 ===")

# -----------------------------------
# 4. 学習ループ
# -----------------------------------
for epoch in range(epochs):

    # 予測値
    y_pred = w * x + b

    # 平均二乗誤差（MSE）
    loss = torch.mean((y_pred - y)**2)

    # 前回の勾配を初期化
    optimizer.zero_grad()

    # 自動微分
    loss.backward()

    # w,bを更新
    optimizer.step()

    # 50回ごとに表示
    if epoch % 50 == 0 or epoch == epochs - 1:
        print(
            f"epoch={epoch:3d} "
            f"loss={loss.item():10.6f} "
            f"w={w.item():8.4f} "
            f"b={b.item():8.4f}"
        )

# -----------------------------------
# 5. 学習結果
# -----------------------------------
print("\n=== 学習結果 ===")
print(f"w = {w.item():.6f}")
print(f"b = {b.item():.6f}")

# -----------------------------------
# 6. 未使用データで予測
# -----------------------------------
with torch.no_grad():
    test_x = torch.tensor(5.0)
    test_y = w * test_x + b

print("\n=== 予測 ===")
print(f"x = {test_x.item():.1f}")
print(f"予測 y = {test_y.item():.4f}")
print("正解 y = 11.0")