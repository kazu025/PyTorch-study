import torch
import torch.nn as nn

#1. モデル生成
model = nn.Linear(1, 1)

#2. 初期パラメータ
with torch.no_grad():
    model.weight.fill_(2.0)
    model.bias.fill_(1.0)

#3. 入力データと正解値
x = torch.tensor([[3.0]])
y_true = torch.tensor([[10.0]])

#4. 損失関数とOptimizer
criterion = nn.MSELoss()

optimizer = torch.optim.SGD(model.parameters(), lr=0.02)

#5. Forward
y_pred = model(x)
loss = criterion(y_pred, y_true)

print("=== Before update ===")
print(f"weight     : {model.weight.item():.4f}")
print(f"bias       : {model.bias.item():.4f}")
print(f"prediction : {y_pred.item():.4f}")
print(f"loss       : {loss.item():.4f}")

#6. backward
loss.backward()

print("\n=== Gradient ===")
for name, param in model.named_parameters():
    print(f"{name}.grad: {param.grad.item():.4f}")

#7. パラメータ更新
optimizer.step()

#8. 更新後の予測と損失
with torch.no_grad():
    y_pred_new = model(x)
    loss_new = criterion(y_pred_new, y_true)

print("\n=== After update ===")
print(f"weight        : {model.weight.item():.4f}")
print(f"bias          : {model.bias.item():.4f}")
print(f"prediction    : {y_pred_new.item():.4f}")
print(f"loss          : {loss_new.item():.4f}")