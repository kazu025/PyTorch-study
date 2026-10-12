"""
12_plot_prediction.py

PyTorchによる学習結果の可視化

目的:
    1. 学習済みモデルを読み込む
    2. 正解の関数 y = x^2 を計算する
    3. モデルの予測値を計算する
    4. Matplotlibで正解と予測を比較する
    5. 予測誤差を確認する
--------------------------------------------------
11で保存したmodel.pthを読み込み、
正解の関数とニューラルネットワークの予測結果をグラフで比較します。

1. x = torch.linspace(-2, 2, 200).reshape(-1, 1)
   指定した範囲を等間隔に分割して値を生成します。
   今回は、-2 <= x <= 2 の範囲を200点にする。

2.squeeze()とnumpy()
  x_np = x.squeeze().numpy()
  ここで、xはtorch.Size([200,1])です。これをx.squeeze()すると、torch.Size([200])に変換する。
  squeeze()は、サイズが1の次元を取り除く、さらに.numpy()でNumpy配列に変換する。

3.MSEとMAE
  MSE(平均二乗誤差) = 1/N Σ(y_pred - y_i)**2
  MAE(平均絶対誤差) = 1/N Σ|y_pred - y_i|
"""

from pathlib import Path

import torch
import matplotlib.pyplot as plt

from model import NeuralNetwork


# -----------------------------------
# 1. 学習済みモデルの読み込み
# -----------------------------------
model_path = Path(__file__).resolve().parent / "model.pth"

model = NeuralNetwork()

state_dict = torch.load(
    model_path,
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(state_dict)
model.eval()

print("=== モデル読み込み完了 ===")


# -----------------------------------
# 2. 評価用データ
# -----------------------------------
x = torch.linspace(-2, 2, 200).reshape(-1, 1)

# 正解
y_true = x**2


# -----------------------------------
# 3. ニューラルネットワークによる予測
# -----------------------------------
with torch.no_grad():
    y_pred = model(x)


# -----------------------------------
# 4. 予測誤差の計算
# -----------------------------------
mse = torch.mean((y_pred - y_true)**2)

mae = torch.mean(torch.abs(y_pred - y_true))

print("\n=== 予測誤差 ===")
print(f"MSE = {mse.item():.6f}")
print(f"MAE = {mae.item():.6f}")


# -----------------------------------
# 5. Matplotlib用にデータを変換
# -----------------------------------
x_np = x.squeeze().numpy()
y_true_np = y_true.squeeze().numpy()
y_pred_np = y_pred.squeeze().numpy()


# -----------------------------------
# 6. グラフ表示
# -----------------------------------
plt.figure(figsize=(9, 6))

# 正解の関数
plt.plot(
    x_np,
    y_true_np,
    label="True: y = x^2",
    linewidth=2
)

# モデルの予測
plt.plot(
    x_np,
    y_pred_np,
    label="Prediction",
    linestyle="--",
    linewidth=2
)

plt.title("PyTorch Neural Network Prediction")

plt.xlabel("x")
plt.ylabel("y")

plt.grid(True)
plt.legend()

plt.tight_layout()

plt.show()