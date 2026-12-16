import torch
import torch.nn as nn

# -----------------------------------
# 1. モデルの作成
# -----------------------------------
model = nn.Linear(1, 1)

# 重みとバイアスを固定
with torch.no_grad():
    model.weight.fill_(2.0)
    model.bias.fill_(1.0)

# -----------------------------------
# 2. 入力データと正解値
# -----------------------------------
x = torch.tensor([[3.0]])
y_true = torch.tensor([[10.0]])

# -----------------------------------
# 3. Forward（予測）
# -----------------------------------
y_pred = model(x)

# -----------------------------------
# 4. 損失関数
# -----------------------------------
# 平均二乗誤差（Mean Squared Error, MSE）を使用
criterion = nn.MSELoss()

loss = criterion(y_pred, y_true)

# -----------------------------------
# 5. 結果表示
# -----------------------------------
print("=== Prediction ===")
print("x      =", x.item())
print("y_pred =", y_pred.item())
print("y_true =", y_true.item())

print("\n=== Loss ===")
print("loss =", loss.item())

# 数式による確認
expected = (y_pred.item() - y_true.item()) ** 2

print("expected =", expected)