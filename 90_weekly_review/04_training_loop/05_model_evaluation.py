import torch
import torch.nn as nn

#1. 学習データ
x_train = torch.tensor([
    [1.0], [2.0], [3.0], [4.0]
])

y_train = torch.tensor([
    [3.0], [5.0], [7.0], [9.0]
])

#2. 評価データ
x_test = torch.tensor([
    [1.5], [2.5], [3.5]
])

y_test = torch.tensor([
    [4.0], [6.0], [8.0]
])

#3. モデル作成
model = nn.Linear(1, 1)

with torch.no_grad():
    model.weight.fill_(0.0)
    model.bias.fill_(0.0)

#4. 損失関数とOptimizer
criterion = nn.MSELoss()

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.01
)

#5. 学習
model.train()

for epoch in range(3000):
    optimizer.zero_grad()

    y_pred = model(x_train)
    loss = criterion(y_pred, y_train)

    loss.backward()
    optimizer.step()

#6. モデルの評価
model.eval()

with torch.no_grad():
    # 学習データに対する損失
    train_pred = model(x_train)
    train_loss = criterion(train_pred, y_train)

    # 評価データに対する損失
    test_pred = model(x_test)
    test_loss = criterion(test_pred, y_test)

#7. 結果表示
print("=== Model Parameter ===")
print(f"weight: {model.weight.item(): .6f}")
print(f"bias  : {model.bias.item(): .6f}")

print("\n=== Evaluation ===")
print(f"Train Loss: {train_loss.item(): .6f}")
print(f"Test Loss : {test_loss.item(): .6f}")

print("\n=== Test Prediction ===")
for x, pred, target in zip(
    x_test, test_pred, y_test
):
    print(
        f"x={x.item():.1f}, "
        f"pred={pred.item():.6f}, "
        f"target={target.item():.1f}"
    )