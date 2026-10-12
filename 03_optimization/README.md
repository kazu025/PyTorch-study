# 03 Optimization

PyTorchの自動微分を利用して、勾配降下法（Gradient Descent）の基本を学習するサンプルプログラムです。

## 学習内容

### 05_gradient_descent.py — 勾配降下法

次の関数の最小値を求めます。

$$
y=(x-3)^2
$$

この関数は、x=3で最小値y=0となります。

導関数は、

$$
\frac{dy}{dx}=2(x-3)
$$

です。

勾配降下法では、次の式によってxを更新します。

$$
x_{\mathrm{new}}=x_{\mathrm{old}}-\eta\frac{dy}{dx}
$$

ここで、$\eta$ は学習率（Learning Rate）です。

## プログラムの処理

1. `requires_grad=True` を指定してTensorを生成する。
2. 関数 `y = (x - 3)**2` を計算する。
3. `y.backward()` で勾配を求める。
4. 勾配を使ってxを更新する。
5. `x.grad.zero_()` で勾配を初期化する。
6. 上記の処理を20回繰り返す。

### パラメータ更新

```python
with torch.no_grad():
    x -= learning_rate * x.grad
```

`torch.no_grad()` は、パラメータ更新処理を自動微分の計算グラフに記録しないために使用します。

### 勾配の初期化

```python
x.grad.zero_()
```

PyTorchでは、`backward()` を実行すると勾配が加算されるため、次回の計算前に初期化します。

## 学習条件

| 項目 | 設定 |
|---|---|
| 初期値 x | 0.0 |
| 学習率 | 0.1 |
| 更新回数 | 20 |
| 目標値 x | 3.0 |
| 最小値 y | 0.0 |

## 実行方法

プロジェクトルートで仮想環境を有効にし、次を実行します。

```powershell
python .\03_optimization\05_gradient_descent.py
```

## 学習のポイント

- 勾配は関数の変化率を表す。
- 勾配の符号によって、パラメータの更新方向が決まる。
- 学習率は、1回の更新量を決める。
- `backward()` は勾配を計算する。
- パラメータの更新は別の処理で行う。
- 学習を繰り返すことで、関数の最小値に近づける。

## 次の学習

`04_linear_regression` — 複数のデータから、直線の重みとバイアスを学習する。