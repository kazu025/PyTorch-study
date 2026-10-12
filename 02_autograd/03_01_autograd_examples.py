import torch

print("== 1 variable ==")
a = torch.tensor(3.0, requires_grad=True)
b = a * a

b.backward()

print("a=", a)
print("b=", b)
print("a.grad=", a.grad)



print("== 2 variables ==")
a = torch.tensor(2.0, requires_grad=True)
c = torch.tensor(4.0, requires_grad=True)

# b = a^2 + c
b = a**2 + c

# 自動微分
b.backward()

print("b = ", b.item())
print("a.grad = ", a.grad.item())
print("c.grad = ", c.grad.item())