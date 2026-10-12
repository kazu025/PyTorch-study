"""
PyTorch Tensor 基礎 2

このプログラムでは以下を確認する。

1. 要素ごとの演算
2. 行列積
3. reshape
4. transpose
"""

import torch


# ============================================================
# 1. Tensorを作成
# ============================================================

a = torch.tensor([
    [1.0, 2.0],
    [3.0, 4.0]
])

b = torch.tensor([
    [5.0, 6.0],
    [7.0, 8.0]
])

print("=== Tensor a ===")
print(a)

print("\n=== Tensor b ===")
print(b)


# ============================================================
# 2. 要素ごとの演算
# ============================================================

print("\n=== Element-wise calculation ===")

print("a + b")
print(a + b)
# 要素ごとの積
print("\na * b")
print(a * b)


# ============================================================
# 3. 行列積
# ============================================================

print("\n=== Matrix multiplication ===")
c = a @ b

# 行列積
print("a @ b")
print(c)
# a @ bと同じ
print("\ntorch.matmul(a, b)")
print(torch.matmul(a, b))


# ============================================================
# 4. reshape
# ============================================================

x = torch.tensor([
    1.0, 2.0, 3.0,
    4.0, 5.0, 6.0
])

print("\n=== Original x ===")
print(x)
print("shape:", x.shape)
print("type(x)")
print(type(x))
y = x.reshape(2, 3)

print("\n=== reshape(2, 3) ===")
print(y)
print("shape:", y.shape)

z = x.reshape(3, 2)

print("\n=== reshape(3, 2) ===")
print(z)
print("shape:", z.shape)


# ============================================================
# 5. transpose
# ============================================================

print("\n=== Transpose ===")

print("y:")
print(y)

print("\ny.T:")
print(y.T)

print("y shape  :", y.shape)
print("y.T shape:", y.T.shape)