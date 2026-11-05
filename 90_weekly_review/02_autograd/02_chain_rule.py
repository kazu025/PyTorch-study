import torch

x = torch.tensor(3.0, requires_grad=True)

# forward
u = 2 * x + 1
y = u ** 2
print("=== Forward ===")
print("x = ", x.item())
print("u = ", u.item())
print("y = ", y.item())

# Backward
y.backward()

print("\n=== Backward ===")
print("x.grad = ", x.grad.item())

# 数式による確認
expected = 4 * (2 * x.item() + 1)
print("expected = ", expected)
