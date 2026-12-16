# PyTorch・Digital Twin週次講座

## 第7回：勾配降下法とoptimizer.step()によるパラメータ更新

- 学習日：2026年11月25日（水）
- 学習テーマ：勾配を使って重みとバイアスを更新する
- 学習目標：勾配降下法の仕組みを理解し、`optimizer.step()` によって損失が変化することを確認する。

---

## 1. 前回の復習

前回は、`loss.backward()` を使用してモデルの重みとバイアスの勾配を計算した。

モデルの基本式は、

$$
\hat{y}=wx+b
$$

今回も次の値を使用する。

$$
x=3,\quad w=2,\quad b=1
$$

正解値は、

$$
y_{\mathrm{true}}=10
$$

予測値を計算すると、

$$
\hat{y}=2\times3+1=7
$$

損失関数には平均二乗誤差（MSE）を使用する。

今回は1要素なので、

$$
L=(7-10)^2=9
$$

となる。

### 前回求めた勾配

重みについて微分すると、

$$
\frac{\partial L}{\partial w}
=
2(wx+b-y_{\mathrm{true}})x
$$

$$
=2(7-10)\times3
$$

$$
\boxed{\frac{\partial L}{\partial w}=-18}
$$

バイアスについて微分すると、

$$
\frac{\partial L}{\partial b}
=
2(wx+b-y_{\mathrm{true}})
$$

$$
=2(7-10)
$$

$$
\boxed{\frac{\partial L}{\partial b}=-6}
$$

| パラメータ | 現在値 | 勾配 |
|---|---:|---:|
| weight | 2.0 | -18.0 |
| bias | 1.0 | -6.0 |

`loss.backward()` によって勾配は計算されるが、重みとバイアス自体は更新されない。

今回の学習では、この勾配を使ってパラメータを更新する。

---

## 2. 勾配降下法（Gradient Descent）とは

勾配降下法は、損失関数の勾配を利用して、損失が小さくなる方向へパラメータを更新する方法。

基本的な更新式は、

$$
\boxed{
w_{\mathrm{new}}
=
w_{\mathrm{old}}
-
\eta\frac{\partial L}{\partial w}
}
$$

バイアスについても同様に、

$$
\boxed{
b_{\mathrm{new}}
=
b_{\mathrm{old}}
-
\eta\frac{\partial L}{\partial b}
}
$$

となる。

| 記号 | 意味 |
|---|---|
| $w_{\mathrm{old}}$ | 更新前の重み |
| $w_{\mathrm{new}}$ | 更新後の重み |
| $b_{\mathrm{old}}$ | 更新前のバイアス |
| $b_{\mathrm{new}}$ | 更新後のバイアス |
| $\eta$ | 学習率（Learning Rate） |
| $\partial L/\partial w$ | 重みに対する損失の勾配 |
| $\partial L/\partial b$ | バイアスに対する損失の勾配 |

### なぜ勾配を引くのか

勾配は、パラメータを増加させたときの損失の変化率を表す。

- 勾配が正の場合：パラメータを減らす方向に更新する。
- 勾配が負の場合：パラメータを増やす方向に更新する。

これにより、局所的に損失が減少する方向へ移動できる。

ただし、学習率が大きすぎると、損失が増加する場合もある。

### 勾配降下法のイメージ

```text
        損失 L
          ^
          |
          |  ● 更新前
          |   \
          |    \
          |     ● 更新後
          |      \
          |       \____
          |            \___ 最小値
          |                \___
          +------------------------> 重み w

                勾配の反対方向へ更新
```

この図は、バイアスを固定して重みだけを変化させた場合の概念図である。

---

## 3. 手計算でパラメータを更新する

今回の学習率は、

$$
\eta=0.01
$$

とする。

### ① 重みの更新

$$
w_{\mathrm{new}}
=
w_{\mathrm{old}}
-
\eta\frac{\partial L}{\partial w}
$$

値を代入する。

$$
w_{\mathrm{new}}
=
2-0.01\times(-18)
$$

$$
=2+0.18
$$

$$
\boxed{w_{\mathrm{new}}=2.18}
$$

### ② バイアスの更新

$$
b_{\mathrm{new}}
=
1-0.01\times(-6)
$$

$$
=1+0.06
$$

$$
\boxed{b_{\mathrm{new}}=1.06}
$$

### ③ 更新後の予測値

更新された重みとバイアスを使って、再びForwardを実行する。

$$
\hat{y}_{\mathrm{new}}
=
2.18\times3+1.06
$$

$$
\boxed{\hat{y}_{\mathrm{new}}=7.6}
$$

### ④ 更新後の損失

$$
L_{\mathrm{new}}
=
(7.6-10)^2
$$

$$
=(-2.4)^2
$$

$$
\boxed{L_{\mathrm{new}}=5.76}
$$

### 更新前後の比較

| 項目 | 更新前 | 更新後 |
|---|---:|---:|
| weight | 2.00 | 2.18 |
| bias | 1.00 | 1.06 |
| prediction | 7.00 | 7.60 |
| loss | 9.00 | 5.76 |

損失は、

$$
9.00\rightarrow5.76
$$

となり、1回の更新で36%減少した。

**今回の条件では、勾配を利用した更新によって損失が小さくなることを確認できる。**

---

## 4. PyTorchのOptimizerとは

PyTorchでは、パラメータを更新するためにOptimizer（最適化アルゴリズム）を使用する。

今回は、基本的な勾配降下法に対応する `torch.optim.SGD` を使用する。

```python
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.01
)
```

### 引数の意味

| 引数 | 意味 |
|---|---|
| `model.parameters()` | 更新対象のパラメータ |
| `lr=0.01` | 学習率 |
| `torch.optim.SGD` | SGDによる更新処理を行うOptimizer |

`SGD` は Stochastic Gradient Descent の略である。

今回のように1件のデータで1回更新する場合、基本的な勾配降下法と同じ更新式になる。

---

## 5. optimizer.step()の役割

今回の重要な処理は、

```python
optimizer.step()
```

である。

このメソッドは、すでに計算されている勾配を使ってモデルのパラメータを更新する。

今回のSGDの設定では、概念的に次の計算を実行する。

```python
with torch.no_grad():
    for param in model.parameters():
        param -= 0.01 * param.grad
```

これはSGDの内部処理を簡略化したコードである。

### C言語で表すと

組込みC/C++の考え方では、次のようなループに相当する。

```c
for (int i = 0; i < param_count; i++) {
    param[i] -= learning_rate * grad[i];
}
```

このような更新処理を、PyTorchではOptimizerに任せることができる。

### model.parameters()との関係

```python
model.parameters()
```

は、モデルに登録されたパラメータを取得する。

以前学習した、

```python
model.named_parameters()
```

は、名前とパラメータを組にして取得する。

Optimizerには、更新対象となるパラメータを渡す。

---

## 6. Pythonによる動作確認

保存先：

`90_weekly_review/04_training_loop/01_optimizer_step.py`

```python
import torch
import torch.nn as nn

# 1. モデル作成
model = nn.Linear(1, 1)

# 2. 初期パラメータの設定
with torch.no_grad():
    model.weight.fill_(2.0)
    model.bias.fill_(1.0)

# 3. 入力データと正解値
x = torch.tensor([[3.0]])
y_true = torch.tensor([[10.0]])

# 4. 損失関数とOptimizer
criterion = nn.MSELoss()

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.01
)

# 5. Forward
y_pred = model(x)
loss = criterion(y_pred, y_true)

print("=== Before update ===")
print(f"weight     : {model.weight.item():.4f}")
print(f"bias       : {model.bias.item():.4f}")
print(f"prediction : {y_pred.item():.4f}")
print(f"loss       : {loss.item():.4f}")

# 6. Backward
loss.backward()

print("\n=== Gradient ===")
for name, param in model.named_parameters():
    print(f"{name}.grad: {param.grad.item():.4f}")

# 7. パラメータ更新
optimizer.step()

# 8. 更新後の予測と損失
with torch.no_grad():
    y_pred_new = model(x)
    loss_new = criterion(y_pred_new, y_true)

print("\n=== After update ===")
print(f"weight     : {model.weight.item():.4f}")
print(f"bias       : {model.bias.item():.4f}")
print(f"prediction : {y_pred_new.item():.4f}")
print(f"loss       : {loss_new.item():.4f}")
```

### 実行コマンド

```powershell
cd F:\010-Pytorch

python .\90_weekly_review\04_training_loop\01_optimizer_step.py
```

### 期待される実行結果

```text
=== Before update ===
weight     : 2.0000
bias       : 1.0000
prediction : 7.0000
loss       : 9.0000

=== Gradient ===
weight.grad: -18.0000
bias.grad: -6.0000

=== After update ===
weight     : 2.1800
bias       : 1.0600
prediction : 7.6000
loss       : 5.7600
```

手計算とPyTorchの結果が一致することを確認する。

※これは講義の期待結果であり、実機環境での実行確認結果ではない。

---

## 7. backward()とstep()の違い

ニューラルネットワークの学習では、勾配計算とパラメータ更新は別の処理になっている。

### loss.backward()

```python
loss.backward()
```

- 損失関数から勾配を計算する。
- 計算結果を各パラメータの `.grad` に蓄積する。
- 重みやバイアスの値は更新しない。

### optimizer.step()

```python
optimizer.step()
```

- すでに計算された勾配を利用する。
- Optimizerの更新規則に従ってパラメータを更新する。
- 勾配そのものを計算する処理ではない。

### 比較表

| 処理 | 勾配計算 | パラメータ更新 |
|---|---|---|
| `loss.backward()` | ○ | × |
| `optimizer.step()` | × | ○ |

### 学習処理の流れ

```text
        入力データ
            |
            v
         Forward
            |
            v
        予測値を計算
            |
            v
         MSELoss
            |
            v
          損失
            |
            v
      loss.backward()
            |
            v
         勾配計算
            |
            v
      optimizer.step()
            |
            v
       パラメータ更新
            |
            v
       再度Forward
            |
            v
      更新後の損失確認
```

**重要：勾配を計算する処理と、重みを更新する処理は明確に分離されている。**

---

## 8. 学習率（Learning Rate）の役割

学習率は、勾配を使ってパラメータをどれだけ変化させるかを決める係数である。

更新式は、

$$
w_{\mathrm{new}}
=
w_{\mathrm{old}}
-
\eta\frac{\partial L}{\partial w}
$$

である。

学習率を変えると、パラメータの更新量も変化する。

### 今回のモデルで比較

| 学習率 | 更新後の予測値 | 更新後の損失 |
|---:|---:|---:|
| 0.001 | 7.06 | 8.6436 |
| 0.01 | 7.60 | 5.76 |
| 0.05 | 10.00 | 0.00 |
| 0.10 | 13.00 | 9.00 |
| 0.15 | 16.00 | 36.00 |

今回のモデルでは、学習率0.05で損失が0になる。

ただし、これは単純なモデルと1件のデータに限定した結果である。

一般的なニューラルネットワークでは、学習率が大きすぎると損失が増加したり、学習が不安定になったりすることがある。

### 学習率の考え方

- 小さすぎる：パラメータの更新幅が小さく、収束まで時間がかかる場合がある。
- 適切な値：損失を安定して小さくできる。
- 大きすぎる：最小値を通り越して損失が増加する場合がある。

---

## 9. OpenCV・Digital Twinとの関係

OpenCVで画像から特徴量を抽出し、PyTorchで装置の状態を予測する場合を考える。

例えば、輪郭の面積、幅、高さ、中心座標などをモデルの入力に利用できる。

```text
       実際の装置
           |
           v
       カメラ画像
           |
           v
      OpenCV画像処理
           |
           v
      特徴量の抽出
           |
           v
      PyTorchモデル
           |
           v
       状態量の予測
           |
           v
       実測値と比較
           |
           v
         MSELoss
           |
           v
      loss.backward()
           |
           v
      optimizer.step()
           |
           v
       モデルの改善
```

例えば、画像から取得した情報を使い、装置の位置ずれを推定するモデルを学習させることが考えられる。

この場合、実際に測定した位置ずれとモデルの予測値を比較し、損失を小さくするようパラメータを更新する。

ただし、実際のDigital Twinへ適用するには、十分な学習データや未学習データによる性能評価が必要である。

---

## 10. 理解確認

今回の初期条件を使用する。

$$
w=2,\quad b=1,\quad x=3
$$

勾配は、

$$
\frac{\partial L}{\partial w}=-18
$$

$$
\frac{\partial L}{\partial b}=-6
$$

である。

### 問題

学習率を、

$$
\eta=0.02
$$

に変更した場合、1回の `optimizer.step()` 実行後の重み、バイアス、損失を求める。

### 解答

重みの更新：

$$
w_{\mathrm{new}}
=
2-0.02\times(-18)
$$

$$
\boxed{w_{\mathrm{new}}=2.36}
$$

バイアスの更新：

$$
b_{\mathrm{new}}
=
1-0.02\times(-6)
$$

$$
\boxed{b_{\mathrm{new}}=1.12}
$$

更新後の予測値：

$$
\hat{y}
=
2.36\times3+1.12
$$

$$
\boxed{\hat{y}=8.2}
$$

損失：

$$
L=(8.2-10)^2
$$

$$
\boxed{L=3.24}
$$

期待される出力：

```text
=== After update ===
weight     : 2.3600
bias       : 1.1200
prediction : 8.2000
loss       : 3.2400
```

---

## 11. 今日の要点

### 勾配降下法

- 損失関数の勾配を利用してパラメータを更新する。
- 勾配の反対方向に更新する。
- 学習率によって更新量が決まる。
- 学習率が大きすぎると損失が増加する場合がある。

### PyTorchのOptimizer

- `torch.optim.SGD` は基本的な最適化アルゴリズム。
- `model.parameters()` で更新対象を指定する。
- `loss.backward()` で勾配を計算する。
- `optimizer.step()` でパラメータを更新する。
- `optimizer.step()` は勾配を自動的にはリセットしない。

### 今回の重要な数式

$$
\boxed{
\theta_{\mathrm{new}}
=
\theta_{\mathrm{old}}
-
\eta\nabla_{\theta}L
}
$$

ここで、$\theta$ は重みやバイアスなどのパラメータを表す。

---

## 12. 次回予告

**第8回：学習ループとoptimizer.zero_grad()**

次回は、今回の処理を繰り返す学習ループを作成する。

```python
for epoch in range(10):

    optimizer.zero_grad()

    y_pred = model(x)

    loss = criterion(y_pred, y_true)

    loss.backward()

    optimizer.step()
```

特に、

```python
optimizer.zero_grad()
```

が必要な理由を学ぶ。

PyTorchでは勾配が蓄積されるため、学習ループで意図しない勾配の加算を防ぐ必要がある。

これまで学習してきた、

```text
テンソル
   |
   v
自動微分
   |
   v
ニューラルネットワーク
   |
   v
損失関数
   |
   v
勾配計算
   |
   v
パラメータ更新
   |
   v
学習ループ
```

という一連の流れを完成させる。

最終的には、この基本構造を画像分類やセンサデータを利用したDigital Twinの学習モデルへ応用していく。