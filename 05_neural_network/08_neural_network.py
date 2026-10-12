"""
08_neural_network.py

PyTorchによるニューラルネットワーク

目的:
    1. nn.Linearで隠れ層を作成する
    2. ReLUによる非線形変換を学ぶ
    3. y = x^2 をニューラルネットワークで近似する
    4. 学習による損失の減少を確認する

--------------------------------------------------
08では、ニューラルネットワークの構築(隠れ層とReLU)に進みます。
07では、nn.Linear(1, 1)を使って、直線(y=wx+b)を学習しました。
今回はnn.Linearを2つ接続して、直線だけでなく、曲がった関数も学習できる
ニューラルネットワークを作ります。

1.今回学習させる関数は y = x**2(放物線)
2.ニューラルネットワークの構造
  - 入力層: 1個
  - 隠れ層: 16個のニューロン
  - 出力層: 1個
3.処理の流れ
  入力 : x
      ↓
  nn.Linear(1, 16)
      ↓
  nn.ReLU()
      ↓
  nn.Linear(16, 1)
      ↓
  予測値 y_pred

  ReLU(x) = max(0, x)
          = 0 (x <= 0)
            x (0 < x)
--------------------------------------------------
1. nn.Sequential()...指定した層を順番に実行する仕組み
  - 最初のnn.Linear(1, 16)では、１つの入力から16個の値を計算する
    z_i = w_i * x + bi (i=1,...16)
  - 次にReLU()を適用 h_i = max(0, z_i)
  - nn.Linear(16, 1)で16個の値から1つの予想値を計算
    y_pred = Σv_i * h_i + c
2. torch.optim.Adam()を使って、重みを更新する
   optimizer = torch.optim.Adam(..., ...)
   (07では、SGDを使った)
3. 学習ループは07と同じ構成
   予測 → 損失計算 → 自動微分 -> パラメータ更新
"""

import torch
import torch.nn as nn

# -----------------------------------
# 1. 学習データ
#    y = x^2
# -----------------------------------
torch.manual_seed(0)

x = torch.linspace(-2, 2, 100).reshape(-1, 1)
y = x**2

# -----------------------------------
# 2. ニューラルネットワーク
# -----------------------------------
model = nn.Sequential(
    nn.Linear(1, 16),
    nn.ReLU(),
    nn.Linear(16, 1)
)

print("=== ネットワーク構造 ===")
print(model)

# -----------------------------------
# 3. 損失関数
# -----------------------------------
criterion = nn.MSELoss()

# -----------------------------------
# 4. Optimizer
# -----------------------------------
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01
)

epochs = 2000

print("\n=== 学習開始 ===")

# -----------------------------------
# 5. 学習ループ
# -----------------------------------
for epoch in range(epochs):

    # 予測
    y_pred = model(x)

    # 損失計算
    loss = criterion(y_pred, y)

    # 勾配初期化
    optimizer.zero_grad()

    # 自動微分
    loss.backward()

    # パラメータ更新
    optimizer.step()

    # 200回ごとに表示
    if epoch % 200 == 0 or epoch == epochs - 1:
        print(
            f"epoch={epoch:4d} "
            f"loss={loss.item():10.6f}"
        )

# -----------------------------------
# 6. 学習結果
# -----------------------------------
model.eval()

print("\n=== 予測結果 ===")

with torch.no_grad():

    test_x = torch.tensor([
        [-2.0],
        [-1.0],
        [0.0],
        [1.0],
        [2.0]
    ])

    test_y = model(test_x)

    for i in range(len(test_x)):
        xv = test_x[i].item()
        pred = test_y[i].item()
        correct = xv**2

        print(
            f"x={xv:5.1f} "
            f"予測={pred:8.4f} "
            f"正解={correct:8.4f}"
        )