"""
09_nn_module.py

PyTorchのnn.Moduleによるニューラルネットワーク

目的:
    1. nn.Moduleを継承してモデルを定義する
    2. __init__()とforward()の役割を理解する
    3. 学習によって重みを更新する
    4. 学習前後の予測値を比較する
--------------------------------------------------
nn.Moduleを使ったニューラルネットワークのクラスを定義する。
08では、model = nn.Sequential()を使ってネットワークを作成しました。
今回は、同じネットわーうをPythonのクラスとして定義します。

1. 学習する関数は y = x**2
2. class NeuralNetwork(nn.Module)
   - nn.Moduleを継承してニューラルネットワーククラスを作成
   - __init__(self)：ネットワーク初期化
     super().__init__()：これによりPyTorchが各層や学習パラメータを適切に管理できるようになる。
3. def forward(): 入力データを受け取って、出力を計算する処理を定義
     h_1 = W_1 * x + b_1
     h_2 = ReLU(h_1)
     y_pred = W_2 * h_2 + b_2
   ここで、forward()は直接呼び出してはいない。y_pred = model(x)を実行すると内部でforward()を実行する
4. forward() と backward()の関係
   - forward() : 順伝搬
     入力x → fc1 → ReLU → fc2 → 予測値 → 損失を計算(loss = criterion(y_pred, y))
   - backward(): 逆伝搬
     loss.backward(): fc2 → ReLu → fc1の順に勾配を伝搬
     →パラメータ更新 optimizer.step()
   forward()は自分で定義するが、backward()は、通常自分で定義する必要がない、Pytorchの自動微分機能が、
   順方向の計算をもとに逆伝搬を実行してくれる。
5. model.train()とmodel.eval()
   - model.train(): モデルを学習モードに切り替える
   - model.eval() : モデルを評価モードに切り替える。

6. 今後画像認識のCNN、組み込みセンサーデータを扱うニューラルの基本となる構造
"""

import torch
import torch.nn as nn


# -----------------------------------
# 1. ニューラルネットワークの定義
# -----------------------------------
class NeuralNetwork(nn.Module):

    def __init__(self):
        super().__init__()

        # 入力1 -> 隠れ層16
        self.fc1 = nn.Linear(1, 16)

        # 活性化関数
        self.relu = nn.ReLU()

        # 隠れ層16 -> 出力1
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

print("=== ネットワーク構造 ===")
print(model)

# -----------------------------------
# 4. 学習前の予測
# -----------------------------------
test_x = torch.tensor([
    [-2.0],
    [-1.0],
    [ 0.0],
    [ 1.0],
    [ 2.0]
])

with torch.no_grad():
    before = model(test_x)

print("\n=== 学習前 ===")

for i in range(len(test_x)):
    print(
        f"x={test_x[i].item():5.1f} "
        f"予測={before[i].item():8.4f}"
    )


# -----------------------------------
# 5. 損失関数とOptimizer
# -----------------------------------
criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01
)

epochs = 2000


# -----------------------------------
# 6. 学習ループ
# -----------------------------------
print("\n=== 学習開始 ===")

model.train()

for epoch in range(epochs):

    # 順方向の計算
    y_pred = model(x)

    # 損失を計算
    loss = criterion(y_pred, y)

    # 勾配を初期化
    optimizer.zero_grad()

    # 自動微分
    loss.backward()

    # パラメータ更新
    optimizer.step()

    if epoch % 200 == 0 or epoch == epochs - 1:
        print(
            f"epoch={epoch:4d} "
            f"loss={loss.item():10.6f}"
        )


# -----------------------------------
# 7. 学習後の予測
# -----------------------------------
model.eval()

with torch.no_grad():
    after = model(test_x)

print("\n=== 学習後 ===")

for i in range(len(test_x)):

    xv = test_x[i].item()
    pred = after[i].item()
    correct = xv**2

    print(
        f"x={xv:5.1f} "
        f"予測={pred:8.4f} "
        f"正解={correct:8.4f}"
    )


# -----------------------------------
# 8. パラメータ数を確認
# -----------------------------------
total_params = sum(
    p.numel() for p in model.parameters()
)

print("\n=== パラメータ ===")
print(f"総パラメータ数 = {total_params}")

for name, param in model.named_parameters():
    print(
        f"{name:12s} "
        f"shape={str(tuple(param.shape)):10s}"
    )