"""
15_early_stopping.py

検証損失を監視して過学習を抑える早期終了の実験。

目的:
    1. 14_overfitting.py と同じ条件で学習する
    2. 検証損失が改善しない回数を数える
    3. patience 回改善しなければ学習を終了する
    4. 最良時点のパラメータを復元する
    5. 損失と予測結果をPNGファイルに保存する

処理の流れ:
    1. 各エポックで学習データを使って重み・バイアスを更新する。
    2. 検証データでValidation Lossを計算する。
    3. Validation Lossが過去最小なら、重み・バイアスを best_state にコピーする。
    4. 改善しなければ epochs_without_improvement を1増やす。
    5. 200回連続で改善しなければ学習を終了する。
    6. 学習終了時のパラメータではなく、best_state に保存した最良時点のパラメータを復元する。
    7. 復元したモデルで検証・推論する。
"""

from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn


# -----------------------------------
# 1. 乱数の固定と出力先
# -----------------------------------
torch.manual_seed(0)

output_dir = Path(__file__).resolve().parent


# -----------------------------------
# 2. データの作成
#    y = sin(x) + noise
# -----------------------------------
x_train = torch.linspace(-3, 3, 12).reshape(-1, 1)
noise = torch.randn_like(x_train) * 0.4
y_train = torch.sin(x_train) + noise

# 検証データはノイズを含まない
x_val = torch.linspace(-3, 3, 100).reshape(-1, 1)
y_val = torch.sin(x_val)


# -----------------------------------
# 3. ニューラルネットワーク
# -----------------------------------
class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(1, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x)


# -----------------------------------
# 4. モデルと学習条件
# -----------------------------------
model = NeuralNetwork()
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

max_epochs = 5000
patience = 200

train_losses = []
val_losses = []

best_val_loss = float("inf")
best_epoch = 0
best_state = None
epochs_without_improvement = 0


# -----------------------------------
# 5. 学習ループ
# -----------------------------------
print("=== 学習開始 ===")
print(f"最大Epoch = {max_epochs}")
print(f"Patience  = {patience}")

for epoch in range(max_epochs):
    model.train()

    y_pred = model(x_train)
    train_loss = criterion(y_pred, y_train)

    optimizer.zero_grad()
    train_loss.backward()
    optimizer.step()

    # 検証データはパラメータ更新に使用しない
    model.eval()
    with torch.no_grad():
        val_pred = model(x_val)
        val_loss = criterion(val_pred, y_val)

    train_loss_value = train_loss.item()
    val_loss_value = val_loss.item()

    train_losses.append(train_loss_value)
    val_losses.append(val_loss_value)

    # 検証損失が改善したら、最良モデルとカウンタを更新する
    if val_loss_value < best_val_loss:
        best_val_loss = val_loss_value
        best_epoch = epoch + 1
        epochs_without_improvement = 0
        best_state = {
            name: param.detach().clone()
            for name, param in model.state_dict().items()
        }
    else:
        epochs_without_improvement += 1

    if epoch % 50 == 0:
        print(
            f"epoch={epoch:4d} "
            f"train={train_loss_value:10.6f} "
            f"val={val_loss_value:10.6f} "
            f"wait={epochs_without_improvement:3d}"
        )

    # patience 回連続で改善しなければ学習を終了する
    if epochs_without_improvement >= patience:
        stopped_epoch = epoch + 1
        print(f"\nEarly stopping: epoch {stopped_epoch} で学習を終了")
        break
else:
    stopped_epoch = max_epochs
    print("\n最大Epochまで学習")


# -----------------------------------
# 6. 終了時と最良時点のモデルを比較
# -----------------------------------
x_plot = torch.linspace(-3, 3, 300).reshape(-1, 1)

model.eval()
with torch.no_grad():
    stopped_pred = model(x_plot).clone()

# 最良時点のパラメータを復元する
model.load_state_dict(best_state)
model.eval()

with torch.no_grad():
    best_pred = model(x_plot).clone()
    restored_val_loss = criterion(model(x_val), y_val).item()


# -----------------------------------
# 7. 評価結果
# -----------------------------------
print("\n=== 評価結果 ===")
print(f"終了Epoch      = {stopped_epoch}")
print(f"最良Epoch      = {best_epoch}")
print(f"最良Validation = {best_val_loss:.6f}")
print(f"終了Validation = {val_losses[-1]:.6f}")
print(f"復元Validation = {restored_val_loss:.6f}")


# -----------------------------------
# 8. Lossのグラフ
# -----------------------------------
plt.figure(figsize=(10, 6))

plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Validation Loss")
plt.axvline(
    best_epoch - 1,
    color="gray",
    linestyle=":",
    label=f"Best Epoch = {best_epoch}",
)

plt.yscale("log")
plt.xlabel("Epoch")
plt.ylabel("Loss (MSE)")
plt.title("Early Stopping - Training and Validation Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(output_dir / "15_loss.png", dpi=150)
plt.show()


# -----------------------------------
# 9. 予測結果のグラフ
# -----------------------------------
plt.figure(figsize=(10, 6))

x_np = x_plot.squeeze().numpy()

plt.plot(
    x_np,
    torch.sin(x_plot).squeeze().numpy(),
    label="True: sin(x)",
    linewidth=2,
)
plt.scatter(
    x_train.squeeze().numpy(),
    y_train.squeeze().numpy(),
    label="Training Data",
    s=40,
)
plt.plot(
    x_np,
    best_pred.squeeze().numpy(),
    label="Restored Best Model",
    linestyle="--",
)
plt.plot(
    x_np,
    stopped_pred.squeeze().numpy(),
    label="Model at Early Stop",
    linestyle=":",
)

plt.xlabel("x")
plt.ylabel("y")
plt.title("Early Stopping - Prediction")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(output_dir / "15_prediction.png", dpi=150)
plt.show()
