"""
10_model_save_load.py

PyTorch 学習済みモデルの保存と読み込み

目的:
    1. nn.Moduleでモデルを定義する
    2. y = x^2 を学習する
    3. state_dict()でパラメータを保存する
    4. 新しいモデルへパラメータを読み込む
    5. 保存前と読み込み後の予測を比較する
--------------------------------------------------
09では、nn.Moduleを継承して、ニューラルネットワークをクラスとして定義
今回は、モデルを学習させた後、重みとバイアスをファイルに保存時、
新しいモデルに読み込ませて、予測する方法を学びます。
1.ニューラルネットワークを学習: loss.backward() → optimizer.step()
2.学習結果を保存: torch.save(model.state_dict(), ...) → model.pth
3.新しいモデルに読み込む: model.load_state_dict(...)
4.学習を行わずに予測
--------------------------------------------------
1. model.state_dict()とは、モデルの学習済みパラメータなどを格納した辞書
2. torch.save()は、PyTorchのオブジェクトをファイルに保存する関数
   .pth は、PyTorchでモデルの重みなどを保存するときによく使われる拡張子
3. torch.load()は、保存したデータを読み込む関数
  - save_path: 読み込むファイルパス
  - map_location="cpu" : CPU上にテンソルを読み込む
  - weight_only=True: 読み込み可能なオブジェクトを制限する安全性のための指定


"""

from pathlib import Path

import torch
import torch.nn as nn


# -----------------------------------
# 1. ニューラルネットワークの定義
# -----------------------------------
class NeuralNetwork(nn.Module):

    def __init__(self):
        super().__init__()

        self.fc1 = nn.Linear(1, 16)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(16, 1)

    def forward(self, x):

        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)

        return x


# -----------------------------------
# 2. 学習データ
#    y = x^2
# -----------------------------------
torch.manual_seed(0)

x = torch.linspace(-2, 2, 100).reshape(-1, 1)
y = x**2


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
# 4. モデルを学習する
# -----------------------------------
print("=== 学習開始 ===")

model.train()

for epoch in range(epochs):

    y_pred = model(x)

    loss = criterion(y_pred, y)

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    if epoch % 200 == 0 or epoch == epochs - 1:
        print(
            f"epoch={epoch:4d} "
            f"loss={loss.item():10.6f}"
        )


# -----------------------------------
# 5. 学習済みモデルの予測
# -----------------------------------
model.eval()

test_x = torch.tensor([
    [-2.0],
    [-1.0],
    [ 0.0],
    [ 1.0],
    [ 2.0]
])

with torch.no_grad():
    before = model(test_x).clone()


# -----------------------------------
# 6. モデルのパラメータを保存
# -----------------------------------
save_path = Path(__file__).resolve().parent / "model.pth"

torch.save(
    model.state_dict(),
    save_path
)

print("\n=== モデル保存 ===")
print(f"保存先: {save_path}")


# -----------------------------------
# 7. 新しいモデルを作成
# -----------------------------------
loaded_model = NeuralNetwork()


# -----------------------------------
# 8. 保存したパラメータを読み込む
# -----------------------------------
state_dict = torch.load(
    save_path,
    map_location="cpu",
    weights_only=True
)

loaded_model.load_state_dict(state_dict)

loaded_model.eval()

print("\n=== モデル読み込み完了 ===")


# -----------------------------------
# 9. 読み込んだモデルで予測
# -----------------------------------
with torch.no_grad():
    after = loaded_model(test_x)


# -----------------------------------
# 10. 予測結果を比較
# -----------------------------------
print("\n=== 予測結果の比較 ===")

for i in range(len(test_x)):

    xv = test_x[i].item()
    pred_before = before[i].item()
    pred_after = after[i].item()
    correct = xv**2

    print(
        f"x={xv:5.1f} "
        f"保存前={pred_before:8.4f} "
        f"読込後={pred_after:8.4f} "
        f"正解={correct:8.4f}"
    )


# -----------------------------------
# 11. 保存前後の一致確認
# -----------------------------------
same = torch.allclose(before, after)

print("\n=== 一致確認 ===")
print(f"予測値は一致するか: {same}")