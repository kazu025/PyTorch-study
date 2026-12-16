# PyTorch・Digital Twin週次講座

## 第6回：loss.backward()による重みとバイアスの勾配計算

- 学習日：2026年11月18日（水）
- 学習テーマ：損失関数から重みとバイアスの勾配を求める
- 学習目標：`loss.backward()` の動作を理解し、手計算とPyTorchの勾配が一致することを確認する。

---

## 1. 前回の復習

前回は、ニューラルネットワークの最小構成である `nn.Linear` と損失関数 `MSELoss` を学習した。

モデルの計算式は、

$$
\hat{y}=wx+b
$$

今回も、次の値を使用する。

$$
x=3,\quad w=2,\quad b=1
$$

予測値は、

$$
\hat{y}=2\times3+1=7
$$

正解値を10とすると、1要素のMSEは、

$$
L=(7-10)^2=9
$$

となる。

今回は、この損失を小さくするために必要な**重みとバイアスの勾配**を計算する。

---

## 2. 勾配とは

ニューラルネットワークの学習では、損失を小さくする方向に重みとバイアスを調整する。

今回の損失関数は、

$$
\boxed{
L=(wx+b-y_{\mathrm{true}})^2
}
$$

となる。

重み $w$ に関する偏微分は、

$$
\frac{\partial L}{\partial w}
$$

バイアス $b$ に関する偏微分は、

$$
\frac{\partial L}{\partial b}
$$

で表す。

偏微分とは、複数の変数がある関数に対して、注目する変数以外を固定して微分することである。

勾配の符号と大きさから、各パラメータを少し変化させたときに損失がどのように変化するかを判断できる。

---

## 3. 重みについて微分する

損失関数は、

$$
L=(wx+b-y_{\mathrm{true}})^2
$$

である。

連鎖律（Chain Rule）を使うと、

$$
\frac{\partial L}{\partial w}
=
2(wx+b-y_{\mathrm{true}})
\frac{\partial(wx+b-y_{\mathrm{true}})}{\partial w}
$$

となる。

ここで、

$$
\frac{\partial(wx+b-y_{\mathrm{true}})}{\partial w}=x
$$

なので、

$$
\boxed{
\frac{\partial L}{\partial w}
=
2(wx+b-y_{\mathrm{true}})x
}
$$

となる。

今回の値を代入すると、

$$
\frac{\partial L}{\partial w}
=
2(2\times3+1-10)\times3
$$

$$
=2(-3)\times3
$$

$$
\boxed{
\frac{\partial L}{\partial w}=-18
}
$$

重みを少し増加させると、現在の位置では損失が減少する方向にあることを示す。

---

## 4. バイアスについて微分する

同様に、

$$
L=(wx+b-y_{\mathrm{true}})^2
$$

を $b$ について微分する。

$$
\frac{\partial L}{\partial b}
=
2(wx+b-y_{\mathrm{true}})
\frac{\partial(wx+b-y_{\mathrm{true}})}{\partial b}
$$

ここで、

$$
\frac{\partial(wx+b-y_{\mathrm{true}})}{\partial b}=1
$$

なので、

$$
\boxed{
\frac{\partial L}{\partial b}
=
2(wx+b-y_{\mathrm{true}})
}
$$

値を代入すると、

$$
=2(7-10)
$$

$$
\boxed{
\frac{\partial L}{\partial b}=-6
}
$$

となる。

今回の勾配は次のとおり。

| パラメータ | 現在値 | 勾配 |
|---|---:|---:|
| weight | 2.0 | -18.0 |
| bias | 1.0 | -6.0 |

---

## 5. 計算グラフ

順伝播（Forward）では、予測値と損失を計算する。

逆伝播（Backward）では、損失から各パラメータへ勾配を伝える。

```text
              Forward（順伝播）

     x = 3    w = 2    b = 1
       \        |       /
        \       |      /
         v      v     v
         +-------------+
         |  nn.Linear  |
         |  y = wx + b |
         +-------------+
                |
                v
           y_pred = 7
                |
                v
         +-------------+
10 ----> |   MSELoss   |
正解値   | (7 - 10)^2  |
         +-------------+
                |
                v
             Loss = 9


             Backward（逆伝播）

             Loss = 9
                |
                v
         loss.backward()
                |
          +-----+-----+
          |           |
          v           v
   dL/dw = -18   dL/db = -6
          |           |
          v           v
    weight.grad    bias.grad
```

`backward()` は、計算グラフを逆方向にたどり、連鎖律を使用して勾配を求める。

---

## 6. Pythonで動作確認

保存先：

`90_weekly_review/03_neural_network/03_loss_backward.py`

```python
import torch
import torch.nn as nn

# 1. モデル作成
model = nn.Linear(1, 1)

# 2. 重みとバイアスを固定
with torch.no_grad():
    model.weight.fill_(2.0)
    model.bias.fill_(1.0)

# 3. 入力データと正解値
x = torch.tensor([[3.0]])
y_true = torch.tensor([[10.0]])

# 4. 順伝播
y_pred = model(x)

# 5. 損失計算
criterion = nn.MSELoss()
loss = criterion(y_pred, y_true)

print("=== Before backward ===")
print("prediction:", y_pred.item())
print("loss:", loss.item())

for name, param in model.named_parameters():
    print(name, "grad:", param.grad)

# 6. 逆伝播
loss.backward()

print("\n=== After backward ===")

for name, param in model.named_parameters():
    print(name, "value:", param.item())
    print(name, "grad:", param.grad.item())
```

### 実行コマンド

```powershell
cd F:\010-Pytorch

python .\90_weekly_review\03_neural_network\03_loss_backward.py
```

### 期待される実行結果

```text
=== Before backward ===
prediction: 7.0
loss: 9.0
weight grad: None
bias grad: None

=== After backward ===
weight value: 2.0
weight grad: -18.0
bias value: 1.0
bias grad: -6.0
```

手計算とPyTorchの結果が一致する。

---

## 7. loss.backward()の動作

今回の重要な処理は、

```python
loss.backward()
```

である。

この処理によって、損失関数からモデルの学習パラメータまで勾配が計算される。

計算結果は、各パラメータの `.grad` に蓄積される。

```python
for name, param in model.named_parameters():
    print(name, param.grad)
```

前回学習した `named_parameters()` を使えば、モデルに登録されたパラメータと、その勾配を取得できる。

### backward()実行前後の違い

| 項目 | 実行前 | 実行後 |
|---|---|---|
| weight | 2.0 | 2.0 |
| bias | 1.0 | 1.0 |
| weight.grad | None | -18.0 |
| bias.grad | None | -6.0 |
| loss | 9.0 | 9.0 |

**重要：`loss.backward()` は勾配を計算するだけであり、重みやバイアスの値は更新しない。**

パラメータの更新は、今後学習する `optimizer.step()` が担当する。

### 勾配の蓄積について

PyTorchでは、`.grad` に勾配が加算して蓄積される。

学習を繰り返す場合、通常は以下の処理で勾配をリセットする。

```python
optimizer.zero_grad()
```

勾配のリセット方法と実行タイミングについては、学習ループで詳しく確認する。

---

## 8. OpenCV・Digital Twinとの関係

将来、OpenCVで画像から抽出した特徴量をPyTorchへ入力し、装置の状態を推定する場合を考える。

```text
        カメラ画像
            |
            v
       OpenCV画像処理
            |
            v
     輪郭・面積・位置情報
            |
            v
       PyTorchモデル
            |
            v
          予測値
            |
            v
         MSELoss
            |
            v
      loss.backward()
            |
            v
       パラメータの勾配
```

例えば、画像から取得した特徴量を使って装置の位置ずれや距離などの連続値を予測する場合、MSELossを利用できる。

今回の `backward()` によって、モデルの重みとバイアスに対する損失の勾配が計算される。

ただし、通常のOpenCVやNumPyの処理は、PyTorchの自動微分の計算グラフには含まれない。

---

## 9. 理解確認

次の条件を考える。

$$
x=2,\quad w=3,\quad b=1
$$

正解値は、

$$
y_{\mathrm{true}}=9
$$

モデルは、

$$
\hat{y}=wx+b
$$

損失関数は、

$$
L=(\hat{y}-y_{\mathrm{true}})^2
$$

である。

### 問題

`weight.grad` と `bias.grad` はそれぞれいくつになるか。

### 解答

まず、予測値を求める。

$$
\hat{y}=3\times2+1=7
$$

損失は、

$$
L=(7-9)^2=4
$$

重みの勾配は、

$$
\frac{\partial L}{\partial w}
=2(7-9)\times2
$$

$$
\boxed{\frac{\partial L}{\partial w}=-8}
$$

バイアスの勾配は、

$$
\frac{\partial L}{\partial b}
=2(7-9)
$$

$$
\boxed{\frac{\partial L}{\partial b}=-4}
$$

期待される結果：

```text
weight.grad = -8.0
bias.grad   = -4.0
```

---

## 10. 今日の要点

### ニューラルネットワークと損失

- `nn.Linear` で予測値を計算する。
- `MSELoss` で予測誤差を数値化する。
- 損失関数を重みとバイアスで偏微分する。
- 勾配の符号と大きさから、損失が変化する方向を判断できる。

### 自動微分

- `loss.backward()` によって勾配を自動計算する。
- 勾配は各パラメータの `.grad` に蓄積される。
- `named_parameters()` でパラメータと勾配を確認できる。
- `backward()` だけでは重みとバイアスは更新されない。

### 今回の重要な計算式

$$
\boxed{
\frac{\partial L}{\partial w}
=
2(wx+b-y_{\mathrm{true}})x
}
$$

$$
\boxed{
\frac{\partial L}{\partial b}
=
2(wx+b-y_{\mathrm{true}})
}
$$

---

## 11. 次回予告

**第7回：勾配を使って重みを更新する ― optimizer.step()**

次回は、今回求めた勾配を使って、重みとバイアスを更新する。

基本的な更新式は、

$$
w_{\mathrm{new}}
=
w_{\mathrm{old}}
-
\eta\frac{\partial L}{\partial w}
$$

$$
b_{\mathrm{new}}
=
b_{\mathrm{old}}
-
\eta\frac{\partial L}{\partial b}
$$

である。

ここで、$\eta$ は学習率（learning rate）を表す。

PyTorchでは、

```python
optimizer.step()
```

によって、勾配を利用したパラメータ更新を実行する。

これまで学習した、

```text
Forward
   |
   v
MSELoss
   |
   v
loss.backward()
   |
   v
optimizer.step()
```

という一連の学習処理を完成させていく。

最終的には、この処理を繰り返す学習ループを理解することを目標とする。