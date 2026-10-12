"""
14_overfitting.py

PyTorchによる過学習の実験

目的:
    1. ノイズを含む少数の学習データを作成する
    2. 表現力の高いニューラルネットワークを学習する
    3. Train LossとValidation Lossを記録する
    4. 過学習による予測の変化を確認する
    5. グラフをPNGファイルに保存する
--------------------------------------------------
解説
1. torch.randn_like(x_train)は入力テンソルと同じ形状で、標準正規分布に従う乱数を生成
   y_i = sin(x_i) + ε_i 【ε_i ~ N(0, 0.4^2)】
2. ニューラルネットワークを大きくする。
    self.net = nn.Sequential(
        nn.Linear(1, 64),
        nn.Tanh(),            # 活性化関数をReLU()からtanh()にする
        nn.Linear(64, 64),
        nn.Tanh(),
        nn.Linear(64, 1)
    )
3. Validation Lossは重みの更新に使用しない
    下記のように、validation lossは計算しているが、
    model.eval()
    with torch.no_grad():
        val_pred = model(x_val)
        val_loss = criterion(val_pred, y_val)
    
    val_loss.backward()は実行していない。
    つまり検証データは、重みを直接更新するためには使っていない。

4. 最もよかった時点を記録する。
   if val_loss.item() < best_val_loss:
      best_val_loss = val_loss.item()
      best_epoch = epoch + 1
   ここでは、validation lossの最も小さかった時点を記録する。
   さらに、下記により、その時点におけるパラメータをコピー
   best_state = {
    name: param.detach().clone()
    for name, param in model.state_dict().items()
   }
   
        
"""

from pathlib import Path

import torch
import torch.nn as nn
import matplotlib.pyplot as plt


# -----------------------------------
# 1. 乱数の固定
# -----------------------------------
torch.manual_seed(0)

output_dir = Path(__file__).resolve().parent

# -----------------------------------
# 2. データの作成
#    y = sin(x) + noise
# -----------------------------------
# 少数の学習データ
# torch.linspace(-3, 3, 12)：-3から3までの12個の値を生成する
# .reshape(-1, 1)：12個の値を12行×1列の2次元Tensorにする
x_train = torch.linspace(
    -3, 3, 12
).reshape(-1, 1)

noise = torch.randn_like(x_train) * 0.4
#入力に、正規分布に従う誤差を加える
y_train = torch.sin(x_train) + noise

# 検証データ（ノイズなし）
x_val = torch.linspace(
    -3, 3, 100
).reshape(-1, 1)

y_val = torch.sin(x_val)


# -----------------------------------
# 3. ニューラルネットワーク
# -----------------------------------
class NeuralNetwork(nn.Module):

    def __init__(self):
        super().__init__()
        # ニューラルネットワークの定義
        self.net = nn.Sequential(
            nn.Linear(1, 64),
            nn.Tanh(),         # 活性化関数
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.net(x)


# -----------------------------------
# 4. モデルとOptimizer
# -----------------------------------
model = NeuralNetwork()

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01
)

epochs = 5000

train_losses = []
val_losses = []

best_val_loss = float("inf")
best_epoch = 0
best_state = None


# -----------------------------------
# 5. 学習ループ
# -----------------------------------
print("=== 学習開始 ===")

for epoch in range(epochs):

    # 学習モード
    model.train()

    # 順伝播
    y_pred = model(x_train)

    # Train Loss
    train_loss = criterion(y_pred, y_train)

    # 勾配初期化
    optimizer.zero_grad()

    # 逆伝播
    train_loss.backward()

    # パラメータ更新
    optimizer.step()

    # -----------------------------------
    # 6. Validation Loss
    # -----------------------------------
    model.eval()

    with torch.no_grad():
        val_pred = model(x_val)
        val_loss = criterion(val_pred, y_val)

    train_losses.append(train_loss.item())
    val_losses.append(val_loss.item())

    # 最良モデルの記録
    if val_loss.item() < best_val_loss:
        best_val_loss = val_loss.item()
        best_epoch = epoch + 1
        # modelのパラメータを1つずつ取り出して、コピーした値を
        # best_stateという辞書に保存
        # model.state_dict()を呼び出すと、学習済みのパラメータを
        # 辞書形式で取得できる
        best_state = {
            name: param.detach().clone()
            for name, param in model.state_dict().items()
        }

    # 学習状況
    if epoch % 500 == 0 or epoch == epochs - 1:
        print(
            f"epoch={epoch:4d} "
            f"train={train_loss.item():10.6f} "
            f"val={val_loss.item():10.6f}"
        )


# -----------------------------------
# 7. 最良モデルと最終モデルを比較
# -----------------------------------
x_plot = torch.linspace(
    -3, 3, 300
).reshape(-1, 1)

model.eval()

with torch.no_grad():
    final_pred = model(x_plot).clone()

# 最良時点のパラメータを復元
model.load_state_dict(best_state)
model.eval()

with torch.no_grad():
    best_pred = model(x_plot).clone()


# -----------------------------------
# 8. 最終結果
# -----------------------------------
print("\n=== 評価結果 ===")
print(f"最良Epoch      = {best_epoch}")
print(f"最良Validation = {best_val_loss:.6f}")
print(f"最終Validation = {val_losses[-1]:.6f}")


# -----------------------------------
# 9. Lossのグラフ
# -----------------------------------
plt.figure(figsize=(10, 6))

plt.plot(
    train_losses,
    label="Train Loss"
)

plt.plot(
    val_losses,
    label="Validation Loss"
)

plt.axvline(
    best_epoch - 1,
    color="gray",
    linestyle=":",
    label=f"Best Epoch = {best_epoch}"
)

plt.yscale("log")

plt.xlabel("Epoch")
plt.ylabel("Loss (MSE)")
plt.title("Training and Validation Loss")

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    output_dir / "14_loss.png",
    dpi=150
)

plt.show()


# -----------------------------------
# 10. 予測結果のグラフ
# -----------------------------------
plt.figure(figsize=(10, 6))

x_np = x_plot.squeeze().numpy()

plt.plot(
    x_np,
    torch.sin(x_plot).squeeze().numpy(),
    label="True: sin(x)",
    linewidth=2
)

plt.scatter(
    x_train.squeeze().numpy(),
    y_train.squeeze().numpy(),
    label="Training Data",
    s=40
)

plt.plot(
    x_np,
    best_pred.squeeze().numpy(),
    label="Best Validation Model",
    linestyle="--"
)

plt.plot(
    x_np,
    final_pred.squeeze().numpy(),
    label="Final Model",
    linestyle=":"
)

plt.xlabel("x")
plt.ylabel("y")
plt.title("Overfitting Experiment")

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    output_dir / "14_prediction.png",
    dpi=150
)

plt.show()