# 分類

2次元データを使い、ニューラルネットワークによる二値分類と多クラス分類の基本を学びます。

[プロジェクトのREADME](../README.md) / [前の章：汎化性能と過学習対策](../07_generalization/README.md) / [次の章：データの読み込みとミニバッチ学習](../09_data_loading/README.md)

## ファイルと学習内容

| ファイル | 内容 |
| --- | --- |
| [19_binary_classification.py](19_binary_classification.py) | Logit、Sigmoid、BCE Loss、Accuracy、決定境界 |
| [20_multiclass_classification.py](20_multiclass_classification.py) | 複数Logit、Softmax、Cross Entropy、混同行列、決定領域 |

## 回帰と分類の違い

これまでの回帰では、`y = sin(x)` などの連続した数値を予測しました。二値分類では、入力がクラス0とクラス1のどちらに属するかを予測します。

```text
回帰：入力 → 連続した予測値
分類：入力 → 各クラスに属する確率 → 予測クラス
```

## データ

2つの特徴量 `x1`、`x2` を持つ200件のデータを生成します。

| クラス | ラベル | 分布の中心 |
| --- | ---: | --- |
| クラス0 | 0 | `(-1, -1)` |
| クラス1 | 1 | `(1, 1)` |

ランダムに並べ替え、160件を学習、40件をテストに使用します。

## モデル

```text
入力：x1、x2
      ↓
Linear(2, 8)
      ↓
ReLU
      ↓
Linear(8, 1)
      ↓
Logitを1個出力
```

モデルの最終出力にはSigmoidを入れず、Logitをそのまま返します。

```python
criterion = nn.BCEWithLogitsLoss()
```

`BCEWithLogitsLoss` は、内部でSigmoidと二値交差エントロピーをまとめて計算します。別々に計算するより数値的に安定しています。

予測時は、LogitをSigmoidでクラス1の確率に変換します。

```python
probabilities = torch.sigmoid(logits)
predictions = (probabilities >= 0.5).float()
```

## 実行方法

リポジトリのルート `F:\010-Pytorch` から実行します。

```powershell
python .\08_classification\19_binary_classification.py
python .\08_classification\20_multiclass_classification.py
```

## 確認済み実行結果

| 項目 | 結果 |
| --- | ---: |
| 学習データ数 | 160 |
| テストデータ数 | 40 |
| Train Accuracy | 98.75% |
| Test Accuracy | 100.00% |
| 最終Test Loss | 0.000111 |

テストデータ40件の分類結果です。

| 正解ラベル | 予測ラベル | 件数 | 名称 |
| ---: | ---: | ---: | --- |
| 0 | 0 | 21 | True Negative |
| 0 | 1 | 0 | False Positive |
| 1 | 0 | 0 | False Negative |
| 1 | 1 | 19 | True Positive |

![LossとAccuracy](19_metrics.png)

背景色はクラス1の予測確率、黒い線は確率0.5の決定境界です。丸印が学習データ、×印がテストデータです。

![二値分類の決定境界](19_decision_boundary.png)

## 3クラス分類

クラス0、1、2に対応する3個のLogitを出力します。

```text
入力：x1、x2
      ↓
Linear(2, 16)
      ↓
ReLU
      ↓
Linear(16, 3)
      ↓
[クラス0のLogit, クラス1のLogit, クラス2のLogit]
```

Softmaxは3個のLogitを、合計が1になるクラス確率へ変換します。

```python
probabilities = torch.softmax(logits, dim=1)
```

最もLogitが大きい位置を予測クラスにします。

```python
predictions = torch.argmax(logits, dim=1)
```

学習には `CrossEntropyLoss` を使用します。モデルはSoftmax前のLogitを渡し、正解はOne-hot表現ではなく整数のクラス番号で指定します。

```python
criterion = nn.CrossEntropyLoss()
```

### 二値分類との違い

| 項目 | 二値分類 | 3クラス分類 |
| --- | --- | --- |
| 出力Logit数 | 1 | 3 |
| 確率への変換 | Sigmoid | Softmax |
| Loss | `BCEWithLogitsLoss` | `CrossEntropyLoss` |
| クラス決定 | 確率0.5以上か | 最大Logitの位置 |
| 正解ラベルの形状 | `[データ数, 1]` | `[データ数]` |
| 正解ラベルの型 | 浮動小数点 | `torch.long` |

### 確認済み実行結果

| 項目 | 結果 |
| --- | ---: |
| 全データ数 | 300 |
| 学習データ数 | 240 |
| テストデータ数 | 60 |
| Train Accuracy | 98.75% |
| Test Accuracy | 96.67% |
| 最終Test Loss | 0.168003 |

混同行列は、行が正解クラス、列が予測クラスです。

```text
tensor([[18,  0,  1],
        [ 0, 22,  0],
        [ 1,  0, 18]])
```

60件中58件が正解で、クラス0とクラス2の間で2件を誤分類しました。学習後半はTrain Lossが下がる一方でTest Lossが上がっているため、分類でも過学習を確認できます。

![3クラス分類のLossとAccuracy](20_metrics.png)

背景色はモデルが予測するクラス領域です。丸印が学習データ、×印がテストデータです。

![3クラス分類の決定領域](20_decision_regions.png)

## 学習のポイント

- 二値分類では、出力1個をクラス1のLogitとして扱う。
- SigmoidはLogitを0から1の確率へ変換する。
- `BCEWithLogitsLoss` はSigmoidと二値交差エントロピーをまとめて計算する。
- 確率0.5以上をクラス1、0.5未満をクラス0として予測できる。
- Accuracyは、全データのうち正しく分類できた割合を表す。
- テストデータは勾配計算やパラメータ更新には使用しない。
- 多クラス分類では、クラス数と同じ数のLogitを出力する。
- Softmaxは複数のLogitを合計1のクラス確率へ変換する。
- `argmax` は最もLogitが大きいクラス番号を取得する。
- 混同行列を使うと、どのクラス同士を間違えたか確認できる。
