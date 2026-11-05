import torch
import numpy as np

# 微分を追跡するテンソル
x = torch.tensor(3.0, requires_grad=True)
# 順方向の計算
y = x ** 2

print("=== Forward ===")
print("x =", x.item())
print("y =", y.item())

print("x.requires_grad =", x.requires_grad)
print("y.requires_grad =", y.requires_grad)

# 逆方向の微分計算
y.backward()

print("\n=== Backward ===")
print("x.grad =", x.grad.item())

print("\n=== numpy array ===")
x = np.array([1.0, 2.0, 3.0])
y = x ** 2
print("x =", x)
print("y=x**2")
print("y =", y)

print("\n=== Torch ===")
x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
y = x ** 2

