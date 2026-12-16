# PyTorch・Digital Twin週次講座

## 第8回：学習ループとoptimizer.zero_grad()

- 学習日：2026年12月2日（水）
- 学習テーマ：学習ループと勾配のリセット
- 学習目標：Forward、Loss、Backward、Updateを繰り返す学習ループを理解し、`optimizer.zero_grad()` が必要な理由を説明できるようになる。

---

## 1. 前回の復習

前回は、`optimizer.step()` を使用して、勾配をもとに重みとバイアスを更新した。

モデルの計算式は、

$$
\hat{y}=wx+b
$$

初期条件は、

$$
x=3,\quad w=2,\quad b=1
$$

正解値と学習率は、

$$
y_{\mathrm{true}}=10,\quad\eta=0.01
$$

である。

初期予測値は、

$$
\hat{y}=2\times3+1=7
$$

損失関数にMSEを使用すると、

$$
L=(7-10)^2=9
$$

となる。

前回、1回のパラメータ更新によって以下の結果を得た。

| 項目 | 更新前 | 更新後 |
|---|---:|---:|
| weight | 2.00 | 2.18 |
| bias | 1.00 | 1.06 |
| prediction | 7.00 | 7.60 |
| loss | 9.00 | 5.76 |

今回は、この更新処理を繰り返す学習ループを作成する。

---

## 2. 学習ループとは

ニューラルネットワークの学習では、次の処理を繰り返す。

1. 勾配をリセットする。
2. Forwardで予測値を計算する。
3. 損失関数で誤差を求める。
4. Backwardで勾配を計算する。
5. Optimizerでパラメータを更新する。

### 学習ループの構造

```text
          学習ループ開始
                 |
                 v
       optimizer.zero_grad()
                 |
                 v
             Forward
              model(x)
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
           Epoch終了判定
                 |
           +-----+-----+
           |           |
          継続        終了
           |           |
           +-----> 次Epoch
                       |
                    学習終了
```

今回新しく学ぶ重要概念は、`optimizer.zero_grad()` による勾配のリセットである。

---

## 3. optimizer.zero_grad()が必要な理由

PyTorchでは、`backward()` で計算した勾配が `.grad` に蓄積される。

勾配は毎回上書きされるのではなく、加算される。

数学的には、

$$
g_{\mathrm{stored}}
\leftarrow
g_{\mathrm{stored}}
+
\frac{\partial L}{\partial w}
$$

となる。

### 勾配をリセットしない場合

例えば、1回目の重みの勾配が、

$$
\frac{\partial L_1}{\partial w}=-18
$$

だったとする。

1回目のパラメータ更新後、2回目の重みの勾配は、

$$
\frac{\partial L_2}{\partial w}=-14.4
$$

になる。

しかし、勾配をリセットしなかった場合、`.grad` には、

$$
-18+(-14.4)=-32.4
$$

が蓄積される。

| 状態 | 2回目のweight.grad |
|---|---:|
| zero_grad()あり | -14.4 |
| zero_grad()なし | -32.4 |

通常のSGDでは、今回計算した勾配だけを使って更新したい。

そのため、各学習ステップの前に勾配をリセットする。

### C言語で考える

組込みC/C++のプログラムでは、次のような処理に相当する。

```c
for (int epoch = 0; epoch < 10; epoch++) {
    grad = 0.0f;

    grad += calculate_gradient();

    weight -= learning_rate * grad;
}
```

`grad` を初期化しなければ、前回の勾配が残り、意図しない更新が行われる。

---

## 4. Pythonによる学習ループの実装

保存先：

`90_weekly_review/04_training_loop/02_training_loop.py`

```python
import torch
import torch.nn as nn

# 1. モデル作成
model = nn.Linear(1, 1)

# 2. 初期パラメータ設定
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

# 5. 学習ループ
for epoch in range(10):

    # 勾配のリセット
    optimizer.zero_grad()

    # Forward
    y_pred = model(x)

    # 損失計算
    loss = criterion(y_pred, y_true)

    # Backward
    loss.backward()

    # パラメータ更新
    optimizer.step()

    print(
        f"Epoch {epoch + 1:02d}: "
        f"loss = {loss.item():.6f}"
    )

# 6. 学習終了後の評価
with torch.no_grad():
    y_pred = model(x)
    loss = criterion(y_pred, y_true)

print("\n=== Final Result ===")
print(f"weight     : {model.weight.item():.6f}")
print(f"bias       : {model.bias.item():.6f}")
print(f"prediction : {y_pred.item():.6f}")
print(f"loss       : {loss.item():.6f}")
```

### 実行コマンド

```powershell
cd F:\010-Pytorch

python .\90_weekly_review\04_training_loop\02_training_loop.py
```

### 期待される実行結果

```text
Epoch 01: loss = 9.000000
Epoch 02: loss = 5.760000
Epoch 03: loss = 3.686400
Epoch 04: loss = 2.359296
Epoch 05: loss = 1.509949
Epoch 06: loss = 0.966368
Epoch 07: loss = 0.618475
Epoch 08: loss = 0.395824
Epoch 09: loss = 0.253327
Epoch 10: loss = 0.162130

=== Final Result ===
weight     : 2.803363
bias       : 1.267788
prediction : 9.677877
loss       : 0.103763
```

浮動小数点演算の影響で、実行環境によって末尾の数桁が異なる場合がある。

### 実行結果で確認すること

- Epochが進むにつれて損失が減少している。
- 重みとバイアスが更新されている。
- 予測値が正解値10に近づいている。
- 10回更新後の損失が、最初の9より小さくなっている。

---

## 5. 学習ループの重要な処理

### ① optimizer.zero_grad()

```python
optimizer.zero_grad()
```

前回の学習ステップで蓄積された勾配をリセットする。

現在のPyTorchでは、デフォルトの `set_to_none=True` により、勾配は通常 `None` に設定される。

```python
optimizer.zero_grad(set_to_none=True)
```

既存の勾配テンソルをゼロにする場合は、

```python
optimizer.zero_grad(set_to_none=False)
```

を使用できる。

今回の講座では、前回の勾配をリセットする処理として理解する。

### ② Forward

```python
y_pred = model(x)
```

現在の重みとバイアスを使い、予測値を計算する。

$$
\hat{y}=wx+b
$$

### ③ Loss

```python
loss = criterion(y_pred, y_true)
```

予測値と正解値から損失を求める。

今回のデータは1要素なので、

$$
L=(\hat{y}-y_{\mathrm{true}})^2
$$

となる。

### ④ Backward

```python
loss.backward()
```

計算グラフを逆方向にたどり、重みとバイアスの勾配を計算する。

$$
\frac{\partial L}{\partial w}
$$

$$
\frac{\partial L}{\partial b}
$$

計算された勾配は、それぞれのパラメータの `.grad` に蓄積される。

### ⑤ Update

```python
optimizer.step()
```

勾配を使用して重みとバイアスを更新する。

今回のSGDでは、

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

という更新を行う。

---

## 6. Epochと損失の表示タイミング

Epochとは、学習データ全体を1回使用して学習する単位である。

今回はデータが1件なので、1 Epochにつき1回パラメータを更新する。

次の処理に注目する。

```python
loss = criterion(y_pred, y_true)

loss.backward()
optimizer.step()

print(loss.item())
```

`loss` は `optimizer.step()` より前に計算されている。

したがって、表示される損失は、そのEpochのパラメータ更新前の値である。

### 損失の比較

| 項目 | 損失 |
|---|---:|
| 学習開始前 | 9.000000 |
| 1回更新後 | 5.760000 |
| 5回更新後 | 約0.966368 |
| 10回更新後 | 約0.103763 |

ループ内の10回目で表示される損失は `0.162130` だが、10回更新した後に再計算した損失は `0.103763` となる。

この違いは、損失を計算するタイミングによる。

---

## 7. 損失が減少する仕組み

今回は、損失がどのように減少するかを数学的にも確認する。

予測誤差を、

$$
e=wx+b-y
$$

とする。

損失は、

$$
L=e^2
$$

となる。

重みとバイアスの勾配は、

$$
\frac{\partial L}{\partial w}=2ex
$$

$$
\frac{\partial L}{\partial b}=2e
$$

である。

勾配降下法の更新式から、

$$
w_{\mathrm{new}}=w-2\eta ex
$$

$$
b_{\mathrm{new}}=b-2\eta e
$$

となる。

更新後の予測誤差は、

$$
e_{\mathrm{new}}
=
w_{\mathrm{new}}x+b_{\mathrm{new}}-y
$$

これを整理すると、

$$
\boxed{
e_{\mathrm{new}}
=
\left[1-2\eta(x^2+1)\right]e
}
$$

今回の条件、

$$
x=3,\quad\eta=0.01
$$

を代入すると、

$$
e_{\mathrm{new}}
=
(1-0.2)e
$$

$$
\boxed{e_{\mathrm{new}}=0.8e}
$$

となる。

損失は誤差の二乗なので、

$$
L_{\mathrm{new}}=(0.8e)^2
$$

$$
\boxed{L_{\mathrm{new}}=0.64L}
$$

つまり、今回のモデルでは1回の更新ごとに損失が前回の64%になる。

10回更新した後は、

$$
L_{10}=9\times0.64^{10}
$$

$$
\boxed{L_{10}\approx0.103763}
$$

となる。

これは今回の単純なモデルと学習条件に限定された関係であり、一般的なニューラルネットワークですべて同じように減少するわけではない。

---

## 8. zero_grad()を実行しない場合

次のコードをコメントアウトして実行すると、勾配リセットの効果を確認できる。

```python
# optimizer.zero_grad()
```

この場合、前回の勾配が残る。

例えば、

$$
g_1=-18
$$

$$
g_2=-14.4
$$

だった場合、2回目の勾配は、

$$
g_{\mathrm{stored}}=-18+(-14.4)
$$

$$
\boxed{g_{\mathrm{stored}}=-32.4}
$$

となる。

その結果、通常のSGDとは異なるパラメータ更新が行われる。

**通常の学習ループでは、各学習ステップで勾配をリセットすることが重要である。**

ただし、PyTorchには、複数回の `backward()` の勾配を意図的に蓄積する学習手法もある。

---

## 9. OpenCV・Digital Twinとの関係

これまでのOpenCV学習では、輪郭検出や面積・中心座標の取得を行ってきた。

将来的には、これらの特徴量をPyTorchモデルの入力として利用できる。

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
     輪郭・面積・中心座標
              |
              v
       PyTorch入力データ
              |
              v
      ニューラルネットワーク
              |
              v
           予測値
              |
              v
        正解値と比較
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
        モデルを改善
```

例えば、カメラ画像から抽出した物体の面積と、実際に測定した距離との関係を学習するモデルが考えられる。

学習済みモデルを利用して、取得した特徴量から距離を推定し、Digital Twin上の状態表現に反映できる。

ただし、今回のように学習データが1件だけでは、未知のデータに対する予測性能は評価できない。

実際のDigital Twinへの応用では、複数の学習データと未学習データによる評価が必要となる。

---

## 10. 理解確認

### 問題

あるモデルで、1回目の `backward()` によって、

$$
w.grad=-5
$$

となった。

次のForwardとBackwardで、新しく計算される勾配は、

$$
\frac{\partial L}{\partial w}=-3
$$

だった。

2回目の `backward()` の直前に `optimizer.zero_grad()` を実行した場合と、実行しなかった場合で、`w.grad` はそれぞれいくつになるか。

### 解答

**① zero_grad()を実行した場合**

前回の勾配がリセットされる。

$$
\boxed{w.grad=-3}
$$

**② zero_grad()を実行しなかった場合**

前回の勾配が加算される。

$$
w.grad=-5+(-3)
$$

$$
\boxed{w.grad=-8}
$$

この違いが、通常の学習ループで勾配をリセットする理由である。

---

## 11. 今日の要点

### 学習ループ

- ニューラルネットワークの学習では、Forward、Loss、Backward、Updateを繰り返す。
- Epochは学習データ全体を1回使用する単位。
- 今回はデータが1件なので、1 Epochにつき1回の更新を行う。
- 学習が進むと、今回の条件では損失が徐々に減少する。

### optimizer.zero_grad()

- PyTorchの勾配は、通常 `.grad` に加算して蓄積される。
- `optimizer.zero_grad()` は、前回の勾配をリセットする。
- 勾配をリセットしない場合、意図しない更新になることがある。
- 一方、勾配を意図的に蓄積する学習方法も存在する。

### 学習ループの基本コード

```python
for epoch in range(10):

    optimizer.zero_grad()

    y_pred = model(x)

    loss = criterion(y_pred, y_true)

    loss.backward()

    optimizer.step()
```

この5つの処理が、今後のPyTorchによるニューラルネットワーク学習の基本構造となる。

---

## 12. 次回予告

**第9回：複数の学習データを使った線形回帰**

次回は、1件ではなく複数の学習データを使用する。

例えば、

```python
x = torch.tensor([
    [1.0],
    [2.0],
    [3.0],
    [4.0]
])

y_true = torch.tensor([
    [3.0],
    [5.0],
    [7.0],
    [9.0]
])
```

というデータを使用する。

これらのデータには、

$$
y=2x+1
$$

という関係がある。

次回は、複数データを用いてこの関係を学習し、重みとバイアスが目標値へ近づくことを確認する。

その後、DatasetやDataLoader、モデルの評価、画像分類へ段階的に進む。

最終的には、OpenCVによる画像処理とPyTorchによる学習を組み合わせ、Digital Twinの実現に向けたモデル構築へ応用する。