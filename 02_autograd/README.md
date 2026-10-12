# 02 Autograd

PyTorchの自動微分（Autograd）の基本を学ぶサンプルプログラムです。

`requires_grad=True`、`backward()`、`.grad` を使い、1変数の微分と複数変数の偏微分を確認します。

## 学習内容

### 03_autograd_basic.py — 1変数の自動微分

次の関数をPyTorchで微分します。

$$
y=x^2+3x+1
$$

導関数は、

$$
\frac{dy}{dx}=2x+3
$$

です。

x=2では、微分値は7になります。

また、次の3次関数も確認します。

$$
b=a^3
$$

a=3において、

$$
\frac{db}{da}=3a^2=27
$$

となります。

### 03_01_autograd_examples.py — 自動微分の追加例

1変数の関数、

$$
b=a^2
$$

と、2変数の関数、

$$
b=a^2+c
$$

を使って、自動微分を確認します。

2変数の場合、

$$
\frac{\partial b}{\partial a}=2a
$$

$$
\frac{\partial b}{\partial c}=1
$$

となります。

### 04_autograd_multi.py — 複数変数の偏微分

次の関数を扱います。

$$
b=a^2+3ac+c^2
$$

それぞれの変数で偏微分すると、

$$
\frac{\partial b}{\partial a}=2a+3c
$$

$$
\frac{\partial b}{\partial c}=3a+2c
$$

a=2、c=4を代入すると、

$$
\frac{\partial b}{\partial a}=16
$$

$$
\frac{\partial b}{\partial c}=14
$$

です。

PyTorchの計算結果と、数式による検算結果が一致することを確認します。

## 主要なPyTorch API

| API | 役割 |
|---|---|
| `torch.tensor()` | Tensorの生成 |
| `requires_grad=True` | 自動微分の計算対象として追跡する |
| `backward()` | 計算グラフを逆にたどり勾配を計算する |
| `.grad` | 葉Tensorに蓄積された勾配を参照する |
| `.item()` | 要素数1のTensorからPythonの数値を取得する |

## 実行方法

プロジェクトルートで仮想環境を有効にして、以下を実行します。

```powershell
python .\02_autograd\03_autograd_basic.py
python .\02_autograd\03_01_autograd_examples.py
python .\02_autograd\04_autograd_multi.py
```

## 学習のポイント

- PyTorchは順方向の計算をもとに計算グラフを構築する。
- `backward()` はスカラー出力から逆方向に勾配を計算する。
- 複数変数の関数では、それぞれの入力変数に対する偏微分が計算される。
- `.grad` には `backward()` による勾配が蓄積される。
- 自動微分はニューラルネットワークの重み更新の基礎となる。

## 次の学習

`03_optimization` — 勾配降下法を使ったパラメータの更新。