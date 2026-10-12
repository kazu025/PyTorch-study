"""
05_gradient_descent.py

PyTorchの勾配降下法

目的:
    1. 微分によって勾配を計算する
    2. 勾配を使って変数を更新する
    3. 関数の最小値に近づく様子を確認する
"""

import torch

# -----------------------------------
# 1. 変数の定義
# -----------------------------------
x = torch.tensor(0.0, requires_grad=True)

# 学習率
learning_rate = 0.1

# 繰り返し回数
epochs = 20

print("=== 勾配降下法 ===")
print("y = (x - 3)^2")
print()

# -----------------------------------
# 2. 学習ループ
# -----------------------------------
for epoch in range(epochs):

    # 順方向の計算
    y = (x - 3)**2

    # 自動微分
    y.backward()

    # 計算結果表示
    print(
        f"epoch={epoch:2d} "
        f"x={x.item():8.4f} "
        f"y={y.item():8.4f} "
        f"grad={x.grad.item():8.4f}"
    )

    # -----------------------------------
    # 3. 勾配による変数の更新
    #    xの更新には、自動微分は不要なので、「with torch.no_grad():」
    # -----------------------------------
    with torch.no_grad():
        x -= learning_rate * x.grad

    # -----------------------------------
    # 4. 勾配を初期化
    # -----------------------------------
    x.grad.zero_()

print()
print("=== 最終結果 ===")
print(f"x = {x.item():.6f}")
print(f"y = {(x.item() - 3)**2:.6f}")

"""
y = (x-3)**2
dy/dx = 2(x-3)
X = 0 であるので、
dy/dx = 2(0-3) = -6

勾配降下法
    x_new = x_old - μ(dy/dx)
    x ← x - 0.1 * (-6)

"""