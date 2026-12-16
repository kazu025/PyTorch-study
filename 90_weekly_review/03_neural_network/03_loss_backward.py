import torch
import torch.nn as nn

#1. モデル作成
model = nn.Linear(1, 1)

#2. 重みとバイアスを固定
with torch.no_grad():
    model.weight.fill_(2.0)
    model.bias.fill_(1.0)

#3. 入力と正解
x = torch.tensor([[3.0]])
y_true = torch.tensor([[[10.0]]])

#4. Forward
y_pred = model(x)

#5. 損失計算
criterion = nn.MSELoss()
loss = criterion(y_pred, y_true)

print("=== Before backward ===")
print("prediction: ", y_pred.item())
print("loss: ", loss.item())

for name, param in model.named_parameters():
    print(name, "grad: ", param.grad)

#6. Backward
loss.backward()

print("\n=== After backward ===")
for name, param in model.named_parameters():
    print(name, "value: ", param.item())
    print(name, "grad : ", param.grad.item())
