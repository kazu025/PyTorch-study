# PyTorchの損失関数・最適化手法・学習と評価

この資料では、これまでに使用した損失関数と最適化手法、およびニューラルネットワークの学習・検証・評価の流れを整理します。

[プロジェクトのREADME](README.md)

## 全体像

PyTorchの学習は、次の処理を繰り返してモデルの重みとバイアスを調整します。

```text
入力データ
   ↓
model(x)：予測値またはLogitを計算
   ↓
criterion(output, target)：Lossを計算
   ↓
loss.backward()：各パラメータの勾配を計算
   ↓
optimizer.step()：勾配を使ってパラメータを更新
```

それぞれの役割は異なります。

| 要素 | 役割 |
| --- | --- |
| `model` | 入力から予測結果を計算するニューラルネットワーク |
| `criterion` | 予測結果と正解を比較してLossを計算する損失関数 |
| `loss.backward()` | Lossを小さくするために必要な勾配を計算する |
| `optimizer` | 勾配を使って重みとバイアスを更新する最適化器 |

## Model

モデルは通常、`nn.Module`を継承して定義します。

```python
class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(2, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
        )

    def forward(self, x):
        return self.net(x)


model = NeuralNetwork()
```

`nn.Linear`などが持つ重みとバイアスは、学習対象のパラメータとして`model.parameters()`から取得できます。

## 損失関数

損失関数は、モデルの出力と正解の違いを1個のLossとして表します。基本的には、取り組む問題の種類によって選びます。

| 問題 | 損失関数 | モデルの出力 | 正解ラベル |
| --- | --- | --- | --- |
| 回帰 | `nn.MSELoss()` | 連続した予測値 | 浮動小数点、出力と同じ形状 |
| 二値分類 | `nn.BCEWithLogitsLoss()` | 1個のLogit | 0または1の浮動小数点、出力と同じ形状 |
| 多クラス分類 | `nn.CrossEntropyLoss()` | クラス数と同じ数のLogit | クラス番号、`torch.long` |

### MSELoss

`MSELoss`は、数値を予測する回帰で使用します。

```python
criterion = nn.MSELoss()

predictions = model(x)
loss = criterion(predictions, y)
```

予測値と正解値の差を二乗し、その平均をLossにします。

```text
MSE = (予測値 - 正解値)² の平均
```

差を二乗するため、大きく外れた予測には大きなLossが発生します。

### BCEWithLogitsLoss

`BCEWithLogitsLoss`は、クラス0とクラス1を判定する二値分類で使用します。

```python
criterion = nn.BCEWithLogitsLoss()

logits = model(x)
loss = criterion(logits, y)
```

モデルはデータ1件につき1個のLogitを出力します。`BCEWithLogitsLoss`は、Sigmoidと二値交差エントロピーを内部でまとめて計算します。

そのため、Lossを計算する前に自分でSigmoidを呼びません。

```python
# 学習時
logits = model(x)
loss = criterion(logits, y)

# 評価時
probabilities = torch.sigmoid(logits)
predictions = (probabilities >= 0.5).float()
```

正解ラベルは、モデル出力と同じ形状の浮動小数点テンソルにします。

```text
出力Logitの形状： [データ数, 1]
正解ラベルの形状：[データ数, 1]
正解ラベルの値：  0.0 または 1.0
```

### CrossEntropyLoss

`CrossEntropyLoss`は、複数のクラスから1つを選ぶ多クラス分類で使用します。

```python
criterion = nn.CrossEntropyLoss()

logits = model(x)
loss = criterion(logits, y)
```

3クラス分類なら、モデルはデータ1件につき3個のLogitを出力します。

```text
[クラス0のLogit, クラス1のLogit, クラス2のLogit]
```

`CrossEntropyLoss`は、Softmaxに相当する処理と交差エントロピーを内部でまとめて計算します。そのため、Lossを計算する前に自分でSoftmaxを呼びません。

```python
# 学習時
logits = model(x)
loss = criterion(logits, y)

# 各クラスの確率を確認するとき
probabilities = torch.softmax(logits, dim=1)

# 予測クラスを取得するとき
predictions = torch.argmax(logits, dim=1)
```

正解ラベルにはOne-hot表現ではなく、整数のクラス番号を使用します。

```text
出力Logitの形状： [データ数, クラス数]
正解ラベルの形状：[データ数]
正解ラベルの値：  0, 1, 2, ...
正解ラベルの型：  torch.long
```

## 最適化手法

Optimizerは日本語で「最適化手法」「最適化アルゴリズム」と呼ばれます。PyTorchで生成したオブジェクトを指す場合は「最適化器」とも呼びます。

Optimizerは、`backward()`が計算した勾配を使ってモデルのパラメータを更新します。

### SGD

SGDは確率的勾配降下法です。勾配と学習率を使って、パラメータを基本に忠実な方法で更新します。

```python
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.01,
)
```

更新の考え方は次のとおりです。

```text
新しいパラメータ = 現在のパラメータ - 学習率 × 勾配
```

SGDは更新の仕組みを理解しやすい一方、学習率によって学習速度や安定性が変わります。

### Adam

Adamは、過去の勾配と勾配の大きさを利用して、パラメータごとに更新量を調整します。

```python
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01,
)
```

ニューラルネットワークを最初に動かすときの選択肢として使いやすく、これまでの回帰、分類、過学習対策、ミニバッチ学習でも使用しました。

### Weight Decay

`weight_decay`はOptimizerの種類ではなく、重みが大きくなりすぎることを抑える設定です。

```python
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01,
    weight_decay=0.001,
)
```

Weight Decayは過学習対策の1つです。値が大きすぎるとモデルが十分に学習できなくなるため、検証結果を確認しながら調整します。

## 損失関数とOptimizerの関係

損失関数とOptimizerは、別の基準で選びます。

```text
損失関数：何を予測する問題なのかで選ぶ
Optimizer：どのようにパラメータを更新するかで選ぶ
```

例えば、多クラス分類の損失関数に`CrossEntropyLoss`を使い、OptimizerはSGDまたはAdamから選べます。

```python
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
```

```python
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
```

## 学習の流れ

ミニバッチ学習の基本形は次のとおりです。

```python
for epoch in range(epochs):
    model.train()

    for batch_x, batch_y in train_loader:
        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

### 1. 学習モードにする

```python
model.train()
```

モデルを学習モードにします。Dropoutなど、学習時と評価時で動作が変わる層に必要です。

### 2. モデルで予測する

```python
outputs = model(batch_x)
```

`forward()`の処理が呼ばれ、予測値またはLogitが計算されます。

### 3. Lossを計算する

```python
loss = criterion(outputs, batch_y)
```

予測結果と正解を比較し、どの程度外れているか計算します。

### 4. 前回の勾配を消す

```python
optimizer.zero_grad()
```

PyTorchでは勾配が加算されるため、次の勾配計算を行う前に前回の勾配をゼロにします。

### 5. 勾配を計算する

```python
loss.backward()
```

計算グラフを逆向きにたどり、各パラメータがLossに与えた影響を勾配として計算します。結果は各パラメータの`.grad`に保存されます。

この時点では、重みとバイアスはまだ更新されていません。

### 6. パラメータを更新する

```python
optimizer.step()
```

Optimizerが`.grad`に保存された勾配を使い、重みとバイアスを更新します。

## 評価の流れ

評価では、重みとバイアスを更新しません。

```python
model.eval()

with torch.no_grad():
    outputs = model(x_test)
    test_loss = criterion(outputs, y_test)
```

### model.eval()

```python
model.eval()
```

モデルを評価モードにします。Dropoutは無効になり、Batch Normalizationを使用している場合は学習時に記録した統計情報を使います。

### torch.no_grad()

```python
with torch.no_grad():
```

評価中の勾配計算と計算グラフの作成を停止します。評価では`backward()`を行わないため、計算量とメモリ使用量を減らせます。

### 分類精度の計算

二値分類では、LogitをSigmoidで確率に変換して判定します。

```python
probabilities = torch.sigmoid(logits)
predictions = (probabilities >= 0.5).float()
accuracy = (predictions == targets).float().mean().item()
```

多クラス分類では、最大Logitのクラス番号を予測結果にします。

```python
predictions = torch.argmax(logits, dim=1)
accuracy = (predictions == targets).float().mean().item()
```

## 学習・検証・テストの違い

| データ | 用途 | パラメータ更新 |
| --- | --- | --- |
| 学習データ | 重みとバイアスを学習する | する |
| 検証データ | 設定の比較、過学習の確認、Early Stopping | しない |
| テストデータ | 最終的な性能を確認する | しない |

基本的な流れは次のようになります。

```text
各エポック
├─ 学習データ
│   ├─ model.train()
│   ├─ 順伝播
│   ├─ Loss計算
│   ├─ backward()
│   └─ optimizer.step()
│
└─ 検証データ
    ├─ model.eval()
    ├─ torch.no_grad()
    ├─ 順伝播
    └─ Validation LossやAccuracyを記録

学習終了後
└─ テストデータで最終性能を確認
```

Early Stoppingでは、Validation Lossが改善しなくなった時点で学習を終了し、それまでで最もValidation Lossが小さかったモデルのパラメータを使用します。

## 学習と評価を組み合わせた基本形

```python
for epoch in range(epochs):
    # 学習
    model.train()

    for batch_x, batch_y in train_loader:
        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # 検証
    model.eval()

    with torch.no_grad():
        val_outputs = model(x_val)
        val_loss = criterion(val_outputs, y_val)
```

## 選び方の早見表

| やりたいこと | 損失関数 | 最初に試しやすいOptimizer |
| --- | --- | --- |
| 連続した数値を予測する | `MSELoss` | `Adam` |
| 0か1かを分類する | `BCEWithLogitsLoss` | `Adam` |
| 複数クラスから1つを選ぶ | `CrossEntropyLoss` | `Adam` |
| 勾配降下法の基本を確認する | 問題に合う損失関数 | `SGD` |
| 更新方法による違いを比較する | 同じ損失関数 | `SGD`と`Adam`を比較 |

## 間違えやすいポイント

- `loss.backward()`は勾配を計算する処理であり、パラメータを更新する処理ではない。
- 実際にパラメータを更新するのは`optimizer.step()`である。
- `optimizer.zero_grad()`を忘れると、前回の勾配へ新しい勾配が加算される。
- `BCEWithLogitsLoss`の前でSigmoidを呼ばない。
- `CrossEntropyLoss`の前でSoftmaxを呼ばない。
- `CrossEntropyLoss`の正解ラベルは、One-hot表現ではなく`torch.long`型のクラス番号にする。
- 評価時は`model.eval()`と`torch.no_grad()`を使用する。
- 検証データやテストデータでは`backward()`と`optimizer.step()`を実行しない。

## 最低限覚える形

```python
# 準備
model = NeuralNetwork()
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# 学習
model.train()

predictions = model(x_train)
loss = criterion(predictions, y_train)

optimizer.zero_grad()
loss.backward()
optimizer.step()

# 評価
model.eval()

with torch.no_grad():
    predictions = model(x_test)
    test_loss = criterion(predictions, y_test)
```

この基本形に、DataLoader、Accuracy、Early Stopping、Weight Decay、Dropoutなどを必要に応じて追加します。
