# 05 Neural Network

PyTorchを使用して、多層ニューラルネットワークの構築と学習を行うサンプルプログラムです。

`nn.Sequential` を使ったモデル定義と、`nn.Module` を継承したクラスによるモデル定義を比較します。

## 学習内容

次の2次関数をニューラルネットワークで近似します。

$$
y=x^2
$$

入力xは -2 から2までの100点です。

```python
x = torch.linspace(-2, 2, 100).reshape(-1, 1)
y = x**2
```

## ニューラルネットワークの構造

両プログラムとも、次の構成を使用します。

```text
入力 x（1特徴量）
       ↓
nn.Linear(1, 16)
       ↓
nn.ReLU()
       ↓
nn.Linear(16, 1)
       ↓
予測値 y_pred（1出力）
```

ReLUは活性化関数で、次のように定義されます。

$$
\operatorname{ReLU}(x)=\max(0,x)
$$

ReLUを挟むことで、線形層だけでは表現できない非線形な関係も近似できるようになります。

## 08_neural_network.py — nn.Sequential

`nn.Sequential` を使用して、複数の層を順番に接続します。

```python
model = nn.Sequential(
    nn.Linear(1, 16),
    nn.ReLU(),
    nn.Linear(16, 1)
)
```

損失関数は平均二乗誤差（MSE）、最適化にはAdamを使用します。

```python
criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01
)
```

2000エポック学習し、損失の変化と学習後の予測値を確認します。

## 09_nn_module.py — nn.Moduleによるモデル定義

`nn.Module`を継承して、ニューラルネットワークをクラスとして定義します。

```python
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
```

`__init__()`では、使用する層を定義します。

`forward()`では、入力を受け取って出力を計算する順伝搬処理を定義します。

```python
model = NeuralNetwork()
y_pred = model(x)
```

`model(x)`を呼び出すことで、PyTorch内部から`forward()`が実行されます。

逆伝搬については、通常`backward()`を自分で定義する必要はなく、自動微分機能を使用します。

```python
loss.backward()
```

また、09では学習前と学習後の予測値を比較します。

## nn.Sequentialとnn.Moduleの比較

| 項目 | nn.Sequential | nn.Module |
|---|---|---|
| モデル定義 | 層を順番に列挙 | Pythonのクラスで定義 |
| forward() | 内部で処理 | 自分で記述 |
| カスタマイズ | 直列の処理に適する | 複雑な処理にも対応しやすい |
| パラメータ管理 | 自動 | 自動 |
| 主な用途 | シンプルなモデル | 独自モデルの設計 |

## 学習条件

| 項目 | 設定 |
|---|---|
| 学習関数 | y = x² |
| 入力範囲 | -2 ～ 2 |
| 学習データ数 | 100 |
| 隠れ層 | 16ユニット |
| 活性化関数 | ReLU |
| 損失関数 | MSE |
| Optimizer | Adam |
| 学習率 | 0.01 |
| エポック数 | 2000 |
| 学習パラメータ数 | 49 |

## パラメータ数

第1線形層のパラメータ数：

$$
1\times16+16=32
$$

第2線形層のパラメータ数：

$$
16\times1+1=17
$$

合計：

$$
32+17=49
$$

## 実行方法

プロジェクトルートから実行します。

```powershell
python .\05_neural_network\08_neural_network.py
python .\05_neural_network\09_nn_module.py
```

損失が学習とともに小さくなること、学習後の予測値が二次関数の値に近づくことを確認します。

## 学習のポイント

- 複数の線形層と活性化関数を組み合わせてニューラルネットワークを構築できる。
- ReLUによって非線形な関数を近似できる。
- `nn.Sequential`は層を順番につなぐ簡単な方法である。
- `nn.Module`を継承すると、独自のモデル構造を定義できる。
- `forward()`は順伝搬、`loss.backward()`は自動微分による逆伝搬を実行する。
- `model.train()`と`model.eval()`で学習・評価モードを切り替える。
- `model.parameters()`や`model.named_parameters()`で学習パラメータを取得できる。

## 次の学習

`06_model_inference` — 学習済みモデルの保存・読み込みと推論処理の分離。