import torch

# ========================================
# テンソルの形状（shape）の復習
# ========================================

# 1次元テンソル
x = torch.tensor([1, 2, 3, 4, 5, 6])

print("=== 1次元テンソル ===")
print(x)
print("shape:", x.shape)    # 各次元の大きさ
print("ndim :", x.ndim)     # 次元数
print("numel:", x.numel())  # 全要素数

# 2行3列に変形
a = x.reshape(2, 3)

print("\n=== 2行3列 ===")
print(a)
print("shape:", a.shape)
print("ndim :", a.ndim)     # 次元数
print("numel:", a.numel())  # 全要素数


# 3行2列に変形
b = x.reshape(3, 2)

print("\n=== 3行2列 ===")
print(b)
print("shape:", b.shape)
print("ndim :", b.ndim)     # 次元数
print("numel:", b.numel())  # 全要素数
# 6行1列に変形
c = x.reshape(-1, 1)

print("\n=== 6行1列 ===")
print(c)
print("shape:", c.shape)
print("ndim :", c.ndim)     # 次元数
print("numel:", c.numel())  # 全要素数

# ========================================
# reshape()
# ========================================

print("\n=== reshape ===")
x = torch.tensor([1.0, 2.0, 3.0, 4.0])
print(x)
print("shape:", x.shape)
print("ndim :", x.ndim)     # 次元数
print("numel:", x.numel())  # 全要素数


print("- x.reshape(-1, 1)")
x = x.reshape(-1, 1)
print(x)
print("shape:", x.shape)
print("ndim :", x.ndim)     # 次元数
print("numel:", x.numel())  # 全要素数


# ========================================
# arange() / reshape()
# ========================================
print("\n=== arange() / reshape() ===")
y = torch.arange(12)
print("- y=torch.arange(12)")
print(y)
print("shape:", y.shape)
print("ndim :", y.ndim)     # 次元数
print("numel:", y.numel())  # 全要素数

print("- a=y.reshape(3, 4)")
a = y.reshape(3, 4)
print(a)
print("shape:", a.shape)
print("ndim :", a.ndim)     # 次元数
print("numel:", a.numel())  # 全要素数

print("- b=y.reshape(-1, 2)")
b = y.reshape(-1, 2)
print(b)
print("shape:", b.shape)
print("ndim :", b.ndim)     # 次元数
print("numel:", b.numel())  # 全要素数
