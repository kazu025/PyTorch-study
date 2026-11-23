# モデルの評価

学習済みモデルの予測結果を、目的に合った複数の指標で評価する方法を学びます。

[プロジェクトのREADME](../README.md) / [前の章：データの前処理](../10_data_preprocessing/README.md)

## ファイルと学習内容

| ファイル | 内容 |
| --- | --- |
| [29_binary_classification_metrics.py](29_binary_classification_metrics.py) | Accuracy、Precision、Recall、F1 Score、混同行列 |
| [30_classification_threshold.py](30_classification_threshold.py) | 判定しきい値によるPrecisionとRecallの変化 |
| [31_roc_curve_auc.py](31_roc_curve_auc.py) | ROC曲線とAUCによる二値分類モデルの評価 |
| [32_multiclass_classification_metrics.py](32_multiclass_classification_metrics.py) | 3クラスの混同行列とクラスごとの評価指標 |
| [33_k_fold_cross_validation.py](33_k_fold_cross_validation.py) | 5分割交差検証によるモデルの評価 |

## Accuracyだけでは分からないこと

29番では、クラス0が400件、クラス1が100件の偏ったデータを使用します。

```text
クラス0：400件（80%）
クラス1：100件（20%）
```

すべてをクラス0と予測しても、Accuracyは約80%になります。しかし、クラス1は1件も発見できません。

```text
常にクラス0と予測
Accuracyは高く見える
RecallとF1 Scoreは0
```

そのため、分類モデルではAccuracy以外の指標も確認します。

## 混同行列

二値分類の予測結果は、4種類に分けられます。

| 正解 | 予測 | 名前 | 意味 |
| ---: | ---: | --- | --- |
| 0 | 0 | True Negative | クラス0を正しく0と予測 |
| 0 | 1 | False Positive | クラス0を誤って1と予測 |
| 1 | 0 | False Negative | クラス1を見逃して0と予測 |
| 1 | 1 | True Positive | クラス1を正しく1と予測 |

```text
                 予測0        予測1
正解0              TN           FP
正解1              FN           TP
```

## 評価指標

### Accuracy

全データのうち、正しく予測できた割合です。

```text
Accuracy = (TP + TN) / 全データ数
```

### Precision

クラス1と予測したデータのうち、本当にクラス1だった割合です。

```text
Precision = TP / (TP + FP)
```

誤検知を少なくしたい場合に重視します。

### Recall

実際のクラス1のうち、正しくクラス1と発見できた割合です。

```text
Recall = TP / (TP + FN)
```

見逃しを少なくしたい場合に重視します。

### F1 Score

PrecisionとRecallのバランスを表します。

```text
F1 = 2 × Precision × Recall / (Precision + Recall)
```

クラス数に偏りがあり、PrecisionとRecallの両方を確認したい場合に役立ちます。

## 実行方法

リポジトリのルート`F:\\010-Pytorch`から実行します。

```powershell
python .\11_model_evaluation\29_binary_classification_metrics.py
```

## 確認するポイント

- Accuracyが高くても、目的のクラスを発見できているとは限らない。
- Precisionは誤検知、Recallは見逃しと関係する。
- F1 ScoreはPrecisionとRecallのバランスを表す。
- 混同行列を見ると、誤分類の内訳を件数で確認できる。
- どの指標を重視するかは、モデルを使用する目的によって変わる。

## 確認済み実行結果

テストデータはクラス0が80件、クラス1が20件でした。

### 常にクラス0と予測

| 指標 | 結果 |
| --- | ---: |
| Accuracy | 80.00% |
| Precision | 0.00% |
| Recall | 0.00% |
| F1 Score | 0.0000 |

Accuracyは80%ですが、クラス1を1件も発見していません。

### 学習したモデル

| 指標 | 結果 |
| --- | ---: |
| Train Accuracy | 91.50% |
| Test Accuracy | 93.00% |
| Precision | 88.24% |
| Recall | 75.00% |
| F1 Score | 0.8108 |
| 最終Test Loss | 0.166947 |

混同行列の内訳です。

| 正解 | 予測 | 件数 | 結果 |
| ---: | ---: | ---: | --- |
| 0 | 0 | 78 | True Negative |
| 0 | 1 | 2 | False Positive |
| 1 | 0 | 5 | False Negative |
| 1 | 1 | 15 | True Positive |

```text
Precision = 15 / (15 + 2) = 88.24%
Recall    = 15 / (15 + 5) = 75.00%
```

モデルはクラス1と予測した17件のうち15件を正しく予測し、実際のクラス1を20件中15件発見しました。

![AccuracyとF1 Score](29_metrics.png)

![混同行列](29_confusion_matrix.png)

## 30番：判定しきい値

二値分類では、モデルが出力したlogitを`sigmoid()`で0から1の確率へ変換し、通常は0.5を基準にクラスを決めます。

```python
probabilities = torch.sigmoid(logits)
predictions = (probabilities >= 0.5).float()
```

0.5は固定された正解ではありません。モデルを使う目的に応じて、判定しきい値を変更できます。

| しきい値 | 起こりやすい変化 |
| ---: | --- |
| 低くする | クラス1と予測しやすくなり、Recallが上がる一方でFPが増えやすい |
| 高くする | クラス1と慎重に予測するため、Precisionが上がる一方でFNが増えやすい |

実行方法です。

```powershell
python .\11_model_evaluation\30_classification_threshold.py
```

確認するポイントです。

- しきい値を変えても、モデルの重みや予測確率そのものは変わらない。
- 変わるのは、確率をクラス0または1に変換する判定結果である。
- 見逃しを減らしたい場合はRecall、誤検知を減らしたい場合はPrecisionを重視する。
- 実際のしきい値は、モデルを使用する目的と誤分類による影響を考えて決める。

確認済み実行結果です。

| しきい値 | Accuracy | Precision | Recall | F1 Score | FP | FN |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.3 | 92.00% | 77.27% | 85.00% | 0.8095 | 5 | 3 |
| 0.5 | 93.00% | 88.24% | 75.00% | 0.8108 | 2 | 5 |
| 0.7 | 89.00% | 90.91% | 50.00% | 0.6452 | 1 | 10 |

しきい値を低くするとクラス1を見つけやすくなり、FNが減りました。一方で、クラス0を誤って1と判定するFPは増えました。しきい値を高くすると反対の変化が起きています。

![しきい値と評価指標](30_threshold_metrics.png)

## 31番：ROC曲線とAUC

ROC曲線は、判定しきい値を1.0から0.0まで変えたときの、次の2つの割合を表します。

```text
縦軸 TPR = TP / (TP + FN)
横軸 FPR = FP / (FP + TN)
```

TPRはRecallと同じです。実際のクラス1をどのくらい発見できたかを表します。FPRは、実際のクラス0を誤って1と判定した割合です。

AUCはROC曲線の下側の面積です。

| AUC | おおよその意味 |
| ---: | --- |
| 1.0に近い | クラス0と1をよく区別できている |
| 0.5付近 | ランダムな予測に近い |

実行方法です。

```powershell
python .\11_model_evaluation\31_roc_curve_auc.py
```

ROC曲線とAUCは、特定の1個のしきい値だけでなく、さまざまなしきい値におけるモデルの分類性能をまとめて確認するために使います。

確認済み実行結果です。

```text
AUC = 0.9784
```

代表的なしきい値では、次のROC座標になりました。

| しきい値 | FPR | TPR（Recall） |
| ---: | ---: | ---: |
| 0.7 | 1.25% | 50.00% |
| 0.5 | 2.50% | 75.00% |
| 0.3 | 6.25% | 85.00% |

しきい値を下げるとクラス1を多く発見できるためTPRが上がりますが、クラス0を誤って1と判定するFPRも上がります。

![ROC曲線](31_roc_curve.png)

## 32番：多クラス分類の評価

多クラス分類では、各データについて最もlogitが大きいクラスを予測結果にします。

```python
predictions = torch.argmax(logits, dim=1)
```

3クラスの混同行列は3行3列になります。行は正解クラス、列は予測クラスです。左上から右下へ並ぶ対角成分が正解件数で、それ以外が誤分類件数です。

各クラスについて、そのクラスを1、それ以外を0と考えることで、Precision、Recall、F1 Scoreを計算できます。

Macro平均は、データ数に関係なく各クラスの指標を同じ重みで平均します。

```text
Macro F1 = (クラス0のF1 + クラス1のF1 + クラス2のF1) / 3
```

実行方法です。

```powershell
python .\11_model_evaluation\32_multiclass_classification_metrics.py
```

確認済み実行結果です。

```text
tensor([[64,  3,  1],
        [ 3, 24,  1],
        [ 0,  0,  4]])
```

| クラス | テスト件数 | Precision | Recall | F1 Score |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 68 | 95.52% | 94.12% | 0.9481 |
| 1 | 28 | 88.89% | 85.71% | 0.8727 |
| 2 | 4 | 66.67% | 100.00% | 0.8000 |

```text
Accuracy        = 92.00%
Macro Precision = 83.69%
Macro Recall    = 93.28%
Macro F1        = 0.8736
```

クラス2は4件すべてを発見したためRecallは100%です。一方、クラス2と予測した6件のうち正解は4件なので、Precisionは66.67%です。

![多クラス混同行列](32_confusion_matrix.png)

## 33番：K分割交差検証

1回だけ訓練データと検証データに分けると、偶然どのデータが検証側に入ったかによって評価結果が変わることがあります。

K分割交差検証では、データをK個のグループに分け、検証に使用するグループを入れ替えながらK回学習・評価します。

```text
1回目：Fold 1を検証、Fold 2～5を学習
2回目：Fold 2を検証、Fold 1・3～5を学習
3回目：Fold 3を検証、それ以外を学習
4回目：Fold 4を検証、それ以外を学習
5回目：Fold 5を検証、それ以外を学習
```

各回は、前回学習した重みを引き継がず、新しいモデルを作って最初から学習します。最後に5回のAccuracyの平均と標準偏差を確認します。

実行方法です。

```powershell
python .\11_model_evaluation\33_k_fold_cross_validation.py
```

確認済み実行結果です。

| 検証に使用したFold | Accuracy |
| ---: | ---: |
| 1 | 88.33% |
| 2 | 98.33% |
| 3 | 85.00% |
| 4 | 95.00% |
| 5 | 96.67% |

```text
Mean Accuracy       = 92.67%
Standard Deviation  = 5.12%
```

同じモデルと学習条件でも、検証データの違いによってAccuracyは85.00%から98.33%まで変化しました。1回の結果だけでなく、平均とばらつきを確認する意味が分かります。

![5分割交差検証](33_k_fold_accuracy.png)
