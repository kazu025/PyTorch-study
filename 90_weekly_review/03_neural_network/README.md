# PyTorch・Digital Twin週次講座

## 第4回：ニューラルネットワークの最小構成 ― `nn.Linear`

**テーマ：重み（weight）とバイアス（bias）の役割を理解する。**

学習時間の目安は20〜30分です。今回は1つの入力から1つの出力を計算し、モデルの内部で何が起きるかを確認します。学習によるパラメータ更新は次の段階で扱います。

### ファイルの整理

前回の自動微分・連鎖律は `02_autograd` に残し、今回はテーマ別に `03_neural_network` へ整理します。

```text
F:\010-Pytorch\90_weekly_review\
|-- 02_autograd\
|   `-- README.md                 前回までのまとめ
`-- 03_neural_network\
    |-- README.md                 今回のまとめ（このファイル）
    `-- 01_linear_basic.py        下記の実行コードを保存
```

このREADMEの配置先想定：`F:\010-Pytorch\90_weekly_review\03_neural_network\README.md`

同名ファイルがある場合は内容を確認し、既存ファイルを別名で保存してから配置してください。

---

## 1. 前回の復習：自動微分と連鎖律

前回は次の関数を扱いました。

$$
y=(2x+1)^2,\qquad u=2x+1,\qquad y=u^2
$$

連鎖律を使うと、途中の微分を掛け合わせて計算できます。

$$
\frac{dy}{dx}=\frac{dy}{du}\cdot\frac{du}{dx}
$$

$x=3$ では $u=7$ なので、

$$
\frac{dy}{dx}=2u\times2=14\times2=28
$$

PyTorchの `backward()` は、このような微分を自動的に計算します。今後の学習では、入力だけでなく**モデルの重み・バイアスに関する損失の勾配**を求めます。

## 2. 基本式：入力・重み・バイアス・出力

今回のモデルは次の式です。

$$
\boxed{y=wx+b}
$$

| 記号 | 名称 | 役割 |
|---|---|---|
| $x$ | 入力（input） | モデルに与えるデータ |
| $w$ | 重み（weight） | 入力に掛ける係数。直線の傾きを決める |
| $b$ | バイアス（bias） | 出力に加える定数。直線の切片を決める |
| $y$ | 出力（output） | モデルが計算した値 |

```text
x（入力） --> [ × w（重み） ] --> [ + b（バイアス） ] --> y（出力）
    3               × 2                   + 1                7
```

$$
x=3,\quad w=2,\quad b=1
\quad\Longrightarrow\quad y=2\times3+1=7
$$

これは線形回帰と同じ計算です。学習では、データに合うように $w$ と $b$ を調整します。

## 3. `nn.Linear(1, 1)` の意味

```python
import torch.nn as nn

model = nn.Linear(1, 1)
```

引数は `nn.Linear(入力特徴量数, 出力特徴量数)` です。

| 指定 | 意味 |
|---|---|
| 第1引数 `1` | 1件のデータが持つ入力特徴量は1個 |
| 第2引数 `1` | 1件あたりの出力特徴量は1個 |
| `bias=True`（既定） | バイアスを使用する |

引数の `1, 1` は重みとバイアスの値ではありません。重みとバイアスは層の生成時に初期化され、今回の例では後から手動設定します。

`nn.Linear` は一般に $y=xW^\mathsf{T}+b$ を計算する層です。1入力・1出力では $y=wx+b$ になります。バイアスを含むため数学的にはアフィン変換です。これ単独では非線形な関係は表現できず、今後はReLUなどの活性化関数と組み合わせます。

## 4. 実行コード：重み2・バイアス1で出力7を確認

PyTorchを利用できるPython環境で実行します。以下を `03_neural_network\01_linear_basic.py` に保存してください。

```python
import torch
import torch.nn as nn

# 1入力・1出力のモデル
model = nn.Linear(1, 1)

# 動作確認用にパラメータを直接設定する
with torch.no_grad():
    model.weight.fill_(2.0)
    model.bias.fill_(1.0)

# 1件のデータ、入力特徴量1個
x = torch.tensor([[3.0]])

# 順伝播（Forward）
y = model(x)

print("=== Model ===")
print(model)

print("\n=== Parameters ===")
print("weight =", model.weight.item())
print("bias   =", model.bias.item())

print("\n=== Forward ===")
print("x =", x.item())
print("y =", y.item())

print("\n=== Shape ===")
print("x.shape =", x.shape)
print("y.shape =", y.shape)
```

PowerShellでの実行例：

```powershell
Set-Location F:\010-Pytorch
python .\90_weekly_review\03_neural_network\01_linear_basic.py
```

期待出力：

```text
=== Model ===
Linear(in_features=1, out_features=1, bias=True)

=== Parameters ===
weight = 2.0
bias   = 1.0

=== Forward ===
x = 3.0
y = 7.0

=== Shape ===
x.shape = torch.Size([1, 1])
y.shape = torch.Size([1, 1])
```

手計算の $y=2\times3+1=7$ と一致します。

### `torch.no_grad()` と `model(x)`

`torch.no_grad()` は、ブロック内で行う演算を自動微分の記録対象から外します。今回は学習可能なパラメータを直接書き換えるために使います。`fill_()` はテンソルの値をその場で変更します。

ブロックを抜けた後の `y = model(x)` は通常の勾配記録が有効な状態で実行されます。重みとバイアスは引き続き学習可能です。`no_grad()` は、それらを永久に固定する指定ではありません。

`model(x)` が順伝播を行い、出力を計算します。`.item()` は、要素が1個のテンソルからPythonの数値を取り出すために使っています。

## 5. なぜ入力のshapeは `(1, 1)` なのか？

```python
x = torch.tensor([[3.0]])
```

今回は、バッチ次元を含む2次元テンソルを使います。

```text
shape = (バッチ数, 入力特徴量数)
      = (   1   ,      1      )

[[3.0]] = 1件のデータに、1個の入力特徴量
```

`nn.Linear` は最後の次元を入力特徴量として扱います。今回の入出力とパラメータの形状は次のとおりです。

| 対象 | shape |
|---|---|
| 入力 `x` | `(1, 1)` |
| 重み `model.weight` | `(1, 1)`＝（出力特徴量数, 入力特徴量数） |
| バイアス `model.bias` | `(1,)` |
| 出力 `y` | `(1, 1)` |

`nn.Linear(1, 1)` は `torch.tensor([3.0])` のような1次元入力も受け付けますが、ここでは今後の複数データの処理に備えてバッチ次元を明示します。

## 6. OpenCVからPyTorchへ

OpenCVで読み込んだカラー画像は、通常、NumPy配列の `(高さ, 幅, チャンネル数)` で扱います。画像から抽出した面積・幅・高さなどを、モデルの入力特徴量として使えます。

```python
# OpenCVで取得したと仮定した、面積・幅・高さの例
features = torch.tensor([[120.0, 30.0, 40.0]])
feature_model = nn.Linear(3, 1)
prediction = feature_model(features)
```

入力shapeは `(1, 3)`、出力shapeは `(1, 1)` です。これは構造を示す例です。意味のある予測には、正解付きデータによる学習や特徴量のスケール調整などが必要です。

## 7. Digital Twinとの接続

画像やセンサの測定値から実機の状態量を予測し、Digital Twinで可視化する構成を考えられます。

```text
実機・カメラ・センサ
        |
        v
OpenCVで画像取得・前処理 / センサ値の取得
        |
        v
特徴量の抽出 --> PyTorchテンソル
                        |
                        v
                 モデルで状態量を予測
                        |
                        v
                Digital Twinへ反映
                （例：Unityで可視化）
```

今回の `nn.Linear(1, 1)` は、この予測部分を理解する最小の例です。実際には複数入力、非線形な関係、時系列などに応じたモデルを使います。モデルの出力が実機の状態を適切に表すか、データで検証することも必要です。

## 8. 理解確認問題

重み $w=3$、バイアス $b=2$、入力 $x=4$ のとき、次のコードは何を表示するでしょうか？ まずは $y=wx+b$ で手計算してください。

```python
import torch
import torch.nn as nn

model = nn.Linear(1, 1)

with torch.no_grad():
    model.weight.fill_(3.0)
    model.bias.fill_(2.0)

x = torch.tensor([[4.0]])
y = model(x)
print(y.item())
```

<details>
<summary>解答と解説</summary>

$$
y=3\times4+2=14
$$

表示は `14.0` です。入力と出力のshapeは、どちらも `(1, 1)` です。

</details>

## 9. 今回の要点

| 項目 | 内容 |
|---|---|
| 基本式 | $y=wx+b$ |
| 重み | 入力に掛ける係数 |
| バイアス | 出力に加える定数 |
| `nn.Linear(1, 1)` | 入力特徴量1個から出力特徴量1個へ変換 |
| `torch.no_grad()` | パラメータ設定時の演算を自動微分の記録対象から外す |
| 順伝播 | `y = model(x)` |
| 確認した結果 | $x=3, w=2, b=1$ で $y=7$ |
| 入出力shape | 今回はともに `(1, 1)` |

**`nn.Linear` は、入力に重みを掛け、バイアスを加える層です。** 今回は手動設定で計算を確認しました。学習では、予測が正解に近づくように重みとバイアスを調整します。

## 10. 次回：損失関数 `nn.MSELoss`

第5回は、予測値と正解値のずれを数値化する**平均二乗誤差（MSE）**を学びます。

$$
\mathrm{MSE}=\frac{1}{N}\sum_{i=1}^{N}(\hat{y}_i-y_i)^2
$$

ここで $N$ は比較する要素数、$\hat{y}_i$ は予測値、$y_i$ は正解値です。`nn.MSELoss()` は既定で全要素の二乗誤差を平均します。

予測値7、正解値10の1要素なら、

$$
\mathrm{MSE}=(7-10)^2=9
$$

```python
criterion = nn.MSELoss()
prediction = torch.tensor([[7.0]])
target = torch.tensor([[10.0]])
loss = criterion(prediction, target)
print(loss.item())  # 9.0
```

予測値と正解値のshapeをそろえて計算します。今後は、次の流れを順に組み立てます。

```text
予測する --> 損失を求める --> 勾配を求める --> 重み・バイアスを更新する
 Forward       Loss           Backward           Optimizer
```
