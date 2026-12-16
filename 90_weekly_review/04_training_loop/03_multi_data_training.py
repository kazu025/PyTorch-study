import torch
import torch.nn as nn

# 1. 学習データ（4件）
x = torch.tensor([
    [1.0],
    [2.0],
    [3.0],
    [4.0]
])

y_true = torch.tensor([
    [3.0],
    [5.0],
    [7.0],
    [9.0]
])

# 2. モデル作成
model = nn.Linear(1, 1)

# 初期値を固定
with torch.no_grad():
    model.weight.fill_(0.0)
    model.bias.fill_(0.0)

# 3. 損失関数とOptimizer
criterion = nn.MSELoss()
optimizer = torch.optim.SGD(
    model.parameters(), lr=0.01
)

print("x.shape:", x.shape)

# 4. 学習ループ
for epoch in range(1000):
    optimizer.zero_grad()

    y_pred = model(x)
    loss = criterion(y_pred, y_true)

    loss.backward()
    optimizer.step()

    if (epoch + 1) % 200 == 0:
        print(f"Epoch {epoch+1}: loss={loss.item():.6f}")

# 5. 最終結果
with torch.no_grad():
    y_pred = model(x)
    final_loss = criterion(y_pred, y_true)

print("\n=== Final Result ===")
print(f"weight = {model.weight.item():.4f}")
print(f"bias   = {model.bias.item():.4f}")
print(f"loss   = {final_loss.item():.6f}")
print("prediction:")
print(y_pred)