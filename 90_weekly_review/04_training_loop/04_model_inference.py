import torch
import torch.nn as nn

# 1. 学習データ
x_train = torch.tensor([
    [1.0],
    [2.0],
    [3.0],
    [4.0]
])

y_train = torch.tensor([
    [3.0],
    [5.0],
    [7.0],
    [9.0]
])

# 2. モデル作成
model = nn.Linear(1, 1)

with torch.no_grad():
    model.weight.fill_(0.0)
    model.bias.fill_(0.0)

# 3. 損失関数とOptimizer
criterion = nn.MSELoss()

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.01
)

# 4. 学習
model.train()

for epoch in range(3000):
    optimizer.zero_grad()

    y_pred = model(x_train)
    loss = criterion(y_pred, y_train)

    loss.backward()
    optimizer.step()

print("=== Trained Model ===")
print(f"weight: {model.weight.item():.4f}")
print(f"bias  : {model.bias.item():.4f}")

# 5. 未知データ
x_test = torch.tensor([
    [1.5],
    [5.0],
    [6.0]
])

# 6. 推論
model.eval()

with torch.no_grad():
    y_test = model(x_test)

# 7. 結果表示
print("\n=== Inference ===")

for x, y in zip(x_test, y_test):
    print(
        f"x={x.item():.1f}, "
        f"prediction={y.item():.4f}"
    )

print("\nrequires_grad:",
      y_test.requires_grad)