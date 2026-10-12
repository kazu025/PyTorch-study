"""
13_train_test_split.py

PyTorch 学習データとテストデータの分離

目的:
    1. データを学習用80%、テスト用20%に分割する
    2. 学習データだけでモデルを学習する
    3. 未使用データで予測精度を評価する
    4. 学習範囲外の予測（外挿）も確認する
    5. Matplotlibで結果を可視化する
--------------------------------------------------
機械学習では、データを大きく2つにデータを分けます。
 - 学習データ(Training Data) : ニューラルネットワークの重みを更新するため
 - テストデータ(Test Data) : 予測性能評価用データ
 - 例 学習データ : テストデータ = 80 : 20

1. torch.randperm(len(x))
  0~99の整数をランダムに並び替えたTensorを作成する。
  下記のように分割すると同じデータが、学習用とテスト用の両方に入ることはない。
    train_indices = indices[:80]
    test_indices = indices[80:]
2.学習に使用するのは、x_train, y_train
3.Train MSEとTest MSE
  学習後に、次の２つを計算している。
  - train_mse = criterion(train_pred, y_train) : 学習に使用したデータでの誤差
  - test_mse = criterion(test_pred, y_test)    : 学習に使用していないデータでの誤差
  TrainMSEが非常に小さく TestMSEが大きい場合、過学習の兆候となる場合がある
4.補間と外挿の違い
  補間(Interpolation)は、学習に使用した入力範囲内の未知のデータを予測すること。
  外挿(Extrapolation)は、学習した範囲外にあるでデータを予測すること。
"""

import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from model import NeuralNetwork


# -----------------------------------
# 1. データの準備
#    y = x^2
# -----------------------------------
torch.manual_seed(0)

x = torch.linspace(-2, 2, 100).reshape(-1, 1)
y = x**2


# -----------------------------------
# 2. 学習用とテスト用に分割
# -----------------------------------
indices = torch.randperm(len(x))

train_size = int(len(x) * 0.8)

train_indices = indices[:train_size]
test_indices = indices[train_size:]

x_train = x[train_indices]
y_train = y[train_indices]

x_test = x[test_indices]
y_test = y[test_indices]

print("=== データ分割 ===")
print(f"全データ数   = {len(x)}")
print(f"学習データ数 = {len(x_train)}")
print(f"テストデータ数 = {len(x_test)}")


# -----------------------------------
# 3. モデルの作成
# -----------------------------------
model = NeuralNetwork()

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01
)

epochs = 2000


# -----------------------------------
# 4. 学習
#    学習データだけを使用する
# -----------------------------------
print("\n=== 学習開始 ===")

model.train()

for epoch in range(epochs):

    y_pred = model(x_train)

    loss = criterion(y_pred, y_train)

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    if epoch % 200 == 0 or epoch == epochs - 1:
        print(
            f"epoch={epoch:4d} "
            f"train_loss={loss.item():10.6f}"
        )


# -----------------------------------
# 5. 学習データとテストデータの評価
# -----------------------------------
model.eval()

with torch.no_grad():

    train_pred = model(x_train)
    test_pred = model(x_test)

    train_mse = criterion(train_pred, y_train)
    test_mse = criterion(test_pred, y_test)

print("\n=== 評価結果 ===")
print(f"Train MSE = {train_mse.item():.6f}")
print(f"Test  MSE = {test_mse.item():.6f}")


# -----------------------------------
# 6. 学習範囲外の予測
# -----------------------------------
x_extra = torch.tensor([
    [3.0],
    [4.0],
    [5.0]
])

with torch.no_grad():
    y_extra = model(x_extra)

print("\n=== 学習範囲外の予測 ===")

for i in range(len(x_extra)):

    xv = x_extra[i].item()
    pred = y_extra[i].item()
    correct = xv**2

    print(
        f"x={xv:5.1f} "
        f"予測={pred:8.4f} "
        f"正解={correct:8.4f}"
    )

# -----------------------------------
# (パラメータ数の確認）
# -----------------------------------
print("\n=== パラメータ数の確認 ===")
for name, param in model.named_parameters():
    print(f"{name:12s} shape={str(tuple(param.shape)):10s}"
          f" count={param.numel()}")

total = sum(p.numel() for p in model.parameters())
print(f"合計 = {total}")

# -----------------------------------
# 7. グラフ用のデータ
# -----------------------------------
x_plot = torch.linspace(-3, 5, 300).reshape(-1, 1)

with torch.no_grad():
    y_plot = model(x_plot)

y_true_plot = x_plot**2


# -----------------------------------
# 8. グラフ表示
# -----------------------------------
plt.figure(figsize=(10, 6))

# 正解の関数
plt.plot(
    x_plot.squeeze().numpy(),
    y_true_plot.squeeze().numpy(),
    label="True: y = x^2",
    linewidth=2
)

# ニューラルネットワークの予測
plt.plot(
    x_plot.squeeze().numpy(),
    y_plot.squeeze().numpy(),
    label="Prediction",
    linestyle="--",
    linewidth=2
)

# 学習データ
plt.scatter(
    x_train.squeeze().numpy(),
    y_train.squeeze().numpy(),
    label="Train Data",
    s=15,
    alpha=0.5
)

# テストデータ
plt.scatter(
    x_test.squeeze().numpy(),
    y_test.squeeze().numpy(),
    label="Test Data",
    s=35,
    marker="x"
)

# 学習した範囲を表示
plt.axvline(x=-2, color="gray", linestyle=":")
plt.axvline(x=2, color="gray", linestyle=":")

plt.title("Train / Test Split and Extrapolation")

plt.xlabel("x")
plt.ylabel("y")

plt.grid(True)
plt.legend()
plt.tight_layout()

plt.show()