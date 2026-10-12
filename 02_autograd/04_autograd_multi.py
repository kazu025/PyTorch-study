"""
04_autograd_multi.py

PyTorchの自動微分（複数変数）

目的:
    1. 2変数の関数を定義する
    2. backward()で偏微分する
    3. 各変数のgradを確認する
"""

import torch

# -----------------------------------
# 1. 変数の定義
# -----------------------------------
a = torch.tensor(2.0, requires_grad=True)
c = torch.tensor(4.0, requires_grad=True)

# -----------------------------------
# 2. 関数の計算
#    b = a^2 + 3ac + c^2
# -----------------------------------
b = a**2 + 3*a*c + c**2

print("=== 順方向の計算 ===")
print(f"a = {a.item():.2f}")
print(f"c = {c.item():.2f}")
print(f"b = {b.item():.2f}")

# -----------------------------------
# 3. 自動微分
# -----------------------------------
b.backward()

print("\n=== PyTorchによる偏微分 ===")
print(f"db/da = {a.grad.item():.2f}")
print(f"db/dc = {c.grad.item():.2f}")

# -----------------------------------
# 4. 数式による検算
# -----------------------------------
# db/da = 2a + 3c
# db/dc = 3a + 2c

db_da = 2*a.item() + 3*c.item()
db_dc = 3*a.item() + 2*c.item()

print("\n=== 数式による検算 ===")
print(f"db/da = {db_da:.2f}")
print(f"db/dc = {db_dc:.2f}")