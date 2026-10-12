# 04 Linear Regression

PyTorchを使用して、線形回帰（Linear Regression）の基本を学習するサンプルプログラムです。

重みとバイアスを手動で定義する方法と、PyTorchの`nn.Linear`を使う方法を比較します。

## 学習内容

次の一次関数を学習します。

$$
y=2x+1
$$

学習用データは以下の5件です。

| x | y |
|---:|---:|
| 0 | 1 |
| 1 | 3 |
| 2 | 5 |
| 3 | 7 |
| 4 | 9 |

モデルの予測式は、

$$
\hat{y}=wx+b
$$

です。

重みwとバイアスbを学習し、最終的にw=2、b=1に近づけることを目的とします。

## 06_linear_regression.py — 手動で線形回帰を実装

`torch.tensor()`を使用して、学習対象の重みとバイアスを定義します。

```python
w = torch.tensor(0.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)
```

予測値を計算します。

```python
y_pred = w * x + b
```

平均二乗誤差（MSE）を計算します。

```python
loss = torch.mean((y_pred - y)**2)
```

SGDによってパラメータを更新します。

```python
optimizer = torch.optim.SGD([w, b], lr=0.05)
```

学習ループでは、以下を繰り返します。

1. 予測値を計算する
2. 損失を計算する
3. 勾配を初期化する
4. `loss.backward()`で勾配を求める
5. `optimizer.step()`でパラメータを更新する

学習回数は500 Epochです。

## 07_nn_linear.py — nn.Linearを使用した線形回帰

PyTorchの`nn.Linear`を使用して、同じ線形回帰を実装します。

```python
model = nn.Linear(1, 1)
```

`nn.Linear(1, 1)`は、1つの入力特徴量から1つの出力を計算する層です。

内部に重みとバイアスを保持します。

予測値は次のように計算します。

```python
y_pred = model(x)
```

損失関数には`nn.MSELoss()`を使用します。

```python
criterion = nn.MSELoss()
loss = criterion(y_pred, y)
```

オプティマイザには、モデル内部のパラメータを登録します。

```python
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.05
)
```

学習後、`model.weight`と`model.bias`から学習結果を取得できます。

## 06と07の比較

| 処理 | 06：手動定義 | 07：nn.Linear |
|---|---|---|
| 重み・バイアス | `torch.tensor()` | `nn.Linear()`が管理 |
| 予測 | `w * x + b` | `model(x)` |
| 損失関数 | `torch.mean()` | `nn.MSELoss()` |
| パラメータ取得 | `[w, b]` | `model.parameters()` |
| 自動微分 | `loss.backward()` | `loss.backward()` |
| 更新 | `optimizer.step()` | `optimizer.step()` |

数学的には同じ線形回帰を学習しています。

## 平均二乗誤差（MSE）

$$
L=\frac{1}{N}\sum_{i=1}^{N}(\hat{y}_i-y_i)^2
$$

Nはデータ数、yは正解値、ŷは予測値です。

学習の目的は、この損失関数を小さくすることです。

## 学習条件

| 項目 | 設定 |
|---|---|
| 学習データ数 | 5 |
| 学習率 | 0.05 |
| 学習回数 | 500 |
| Optimizer | SGD |
| 損失関数 | MSE |
| 目標の重み | 2.0 |
| 目標のバイアス | 1.0 |

## 実行方法

プロジェクトルートから実行します。

```powershell
python .\04_linear_regression\06_linear_regression.py
python .\04_linear_regression\07_nn_linear.py
```

学習後は、重みとバイアスがそれぞれ2と1に近づくことを確認します。

また、学習に使用していないx=5に対して、予測値が約11になることを確認します。

## 学習のポイント

- 線形回帰では重みとバイアスを学習する。
- 損失関数によって予測値と正解値の差を評価する。
- `backward()`で各パラメータの勾配を計算する。
- `optimizer.step()`でパラメータを更新する。
- `nn.Linear`を使うと、重みとバイアスの管理をPyTorchに任せられる。
- `model.parameters()`を使うことで、学習対象のパラメータをまとめて取得できる。

## 次の学習

`05_neural_network` — 隠れ層と活性化関数を使用したニューラルネットワークの構築。