import torch
import torch.nn as nn

# 1. モデル作成
model = nn.Linear(1, 1)

# 2. 初期パラメータの設定
with torch.no_grad():
    model.weight.fill_(2.0)
    model.bias.fill_(1.0)

# 3. 入力データと正解値
x = torch.tensor([[3.0]])
y_true = torch.tensor([[10.0]])

# 4. 損失関数とOptimizer
criterion = nn.MSELoss()

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.01
)

# 5. 学習ループ
for epoch in range(10):

    # 勾配のリセット
    optimizer.zero_grad()

    # Forward
    y_pred = model(x)

    # 損失計算
    loss = criterion(y_pred, y_true)

    # Backward
    loss.backward()

    # パラメータ更新
    optimizer.step()

    print(
        f"Epoch {epoch + 1:02d}: "
        f"loss = {loss.item():.6f}"
    )

# 6. 学習終了後の評価
with torch.no_grad():
    y_pred = model(x)
    loss = criterion(y_pred, y_true)

print("\n=== Final Result ===")
print(f"weight     : {model.weight.item():.6f}")
print(f"bias       : {model.bias.item():.6f}")
print(f"prediction : {y_pred.item():.6f}")
print(f"loss       : {loss.item():.6f}")