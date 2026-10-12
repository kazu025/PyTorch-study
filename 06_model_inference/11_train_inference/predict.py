"""
predict.py

学習済みモデルによる推論

目的:
    1. 保存されたmodel.pthを読み込む
    2. 学習済みパラメータをモデルへ設定する
    3. 新しい入力値に対して予測する
"""

from pathlib import Path

import torch

from model import NeuralNetwork


# -----------------------------------
# 1. モデルの作成
# -----------------------------------
model = NeuralNetwork()


# -----------------------------------
# 2. 学習済みパラメータの読み込み
# -----------------------------------
model_path = Path(__file__).resolve().parent / "model.pth"

state_dict = torch.load(
    model_path,
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(state_dict)

# 評価モード
model.eval()

print("=== モデル読み込み完了 ===")


# -----------------------------------
# 3. 予測データ
# -----------------------------------
test_x = torch.tensor([
    [-2.0],
    [-1.5],
    [-1.0],
    [ 0.0],
    [ 1.0],
    [ 1.5],
    [ 2.0]
])


# -----------------------------------
# 4. 推論
# -----------------------------------
with torch.no_grad():
    test_y = model(test_x)


# -----------------------------------
# 5. 結果表示
# -----------------------------------
print("\n=== 予測結果 ===")

for i in range(len(test_x)):

    xv = test_x[i].item()
    pred = test_y[i].item()
    correct = xv**2

    error = pred - correct

    print(
        f"x={xv:5.1f} "
        f"予測={pred:8.4f} "
        f"正解={correct:8.4f} "
        f"誤差={error:+8.4f}"
    )