"""
07_nn_linear.py

PyTorchのnn.Linearを使用した線形回帰

目的:
    1. nn.Linearでモデルを定義する
    2. 重みとバイアスを自動的に学習する
    3. 損失関数とOptimizerの関係を理解する
    4. 学習結果を使用して予測する

-------------------------------------------------- 
06では、重みw,バイアスbを自分で定義した
今回はPyTorchが用意しているnn.Linearを使用する
学習する内容は06と同じだが、ニューラルネットワークで使う
標準的な書き方になる。
nn.linear(1,1)は
    y_prec = weight * x + b
を実行する層

1. nn.Linear(1, 1)
  nn.Linear(入力特徴量の数, 出力特徴量の数) ... 入力が１つ、出力が１つ。
2. model.parameters()がモデル内部の学習対象パラメータを返す。
  - model.weight : 重み
  - model.bias   : バイアス
3. nn.MSELoss() 平均二乗誤差を計算する損失関数
  loss = criterion(y_pred, y)
4.loss.backward()を実行すると、
  model.weight.grad ← dloss/dw
  model.bias.grad ← dloss/db
  が計算される。

  処理             06:手動定義        07:nn.Linear
  重み定義         torch.tensor()     nn.Linear()の内部
  予測             w * x + b         model(x)
  損失関数         torch.mean()      nn.MSELoss()
  自動微分         loss.backward()   loss.backword()
  パラメータ更新    optimizer.step()  optimizer.step()
--------------------------------------------------
"""

import torch
import torch.nn as nn

# -----------------------------------
# 1. 学習データ
#    正解は y = 2x + 1
# -----------------------------------
x = torch.tensor([
    [0.0],
    [1.0],
    [2.0],
    [3.0],
    [4.0]
])

y = torch.tensor([
    [1.0],
    [3.0],
    [5.0],
    [7.0],
    [9.0]
])

# -----------------------------------
# 2. モデルの定義
# -----------------------------------
torch.manual_seed(0)

model = nn.Linear(1, 1)

# 初期パラメータを表示
print("=== 初期パラメータ ===")
print(f"weight = {model.weight.item():.6f}")
print(f"bias   = {model.bias.item():.6f}")

# -----------------------------------
# 3. 損失関数
# -----------------------------------
criterion = nn.MSELoss()

# -----------------------------------
# 4. Optimizer
# -----------------------------------
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.05
)

epochs = 500

print("\n=== 学習開始 ===")

# -----------------------------------
# 5. 学習ループ
# -----------------------------------
for epoch in range(epochs):

    # 予測
    y_pred = model(x)

    # 損失の計算
    loss = criterion(y_pred, y)

    # 勾配の初期化
    optimizer.zero_grad()

    # 自動微分
    loss.backward()

    # パラメータ更新
    optimizer.step()

    # 学習状況の表示
    if epoch % 50 == 0 or epoch == epochs - 1:
        print(
            f"epoch={epoch:3d} "
            f"loss={loss.item():10.6f} "
            f"w={model.weight.item():8.4f} "
            f"b={model.bias.item():8.4f}"
        )

# -----------------------------------
# 6. 学習結果
# -----------------------------------
print("\n=== 学習結果 ===")

print(f"weight = {model.weight.item():.6f}")
print(f"bias   = {model.bias.item():.6f}")

# -----------------------------------
# 7. 未使用データで予測
# -----------------------------------
model.eval()

with torch.no_grad():
    test_x = torch.tensor([[5.0]])
    test_y = model(test_x)

print("\n=== 予測 ===")
print(f"x = {test_x.item():.1f}")
print(f"予測 y = {test_y.item():.4f}")
print("正解 y = 11.0")