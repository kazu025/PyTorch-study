# データの前処理

モデルへ入力する前に、特徴量の値を学習しやすい範囲へ整える方法を学びます。

[プロジェクトのREADME](../README.md) / [前の章：データの読み込みとミニバッチ学習](../09_data_loading/README.md) / [次の章：モデルの評価](../11_model_evaluation/README.md)

## ファイルと学習内容

| ファイル | 内容 |
| --- | --- |
| [24_feature_standardization.py](24_feature_standardization.py) | 平均、標準偏差、標準化、学習データの統計量の再利用 |
| [25_compare_standardization.py](25_compare_standardization.py) | 同一条件で標準化なし・ありを比較する実験 |
| [26_minmax_scaling.py](26_minmax_scaling.py) | 最小値・最大値、0〜1への尺度変換、テストデータへの適用 |
| [27_missing_values.py](27_missing_values.py) | `NaN`の検出、列平均による欠損値補完、データリークの防止 |
| [28_categorical_encoding.py](28_categorical_encoding.py) | カテゴリ番号、One-hot Encoding、数値特徴量との結合 |

## 標準化とは

データには、特徴量ごとに単位や値の大きさが異なる場合があります。

```text
x1：およそ -3～3
x2：およそ -300～300
```

標準化は、特徴量ごとに平均を引き、標準偏差で割る処理です。

```text
標準化後の値 = (元の値 - 平均) / 標準偏差
```

```python
train_mean = x_train.mean(dim=0)
train_std = x_train.std(dim=0, unbiased=False)

x_train_standardized = (x_train - train_mean) / train_std
```

標準化後の学習データは、特徴量ごとの平均が0、標準偏差が1付近になります。これにより、一部の特徴量だけが値の大きさによって強く影響することを避け、学習を安定させやすくなります。

## テストデータの標準化

テストデータには、学習データから求めた平均と標準偏差を使用します。

```python
x_test_standardized = (x_test - train_mean) / train_std
```

テストデータ自身から平均と標準偏差を計算すると、評価時に本来知ることのできないテストデータの情報を前処理へ使用することになります。これはデータリークと呼ばれ、正しい評価ができなくなる原因になります。

```text
学習データ
   ↓ 平均・標準偏差を計算
train_mean・train_std
   ├─ 学習データの変換に使用
   └─ テストデータの変換にも使用
```

## 実行方法

リポジトリのルート`F:\\010-Pytorch`から実行します。

```powershell
python .\10_data_preprocessing\24_feature_standardization.py
```

## 確認済み実行結果

```text
標準化前の学習データ
平均       = [-0.0022, -17.452]
標準偏差   = [1.3546, 138.8808]

標準化後の学習データ
平均       = [ほぼ0, ほぼ0]
標準偏差   = [1.0, 1.0]

標準化後のテストデータ
平均       = [0.0433, -0.0369]
```

テストデータの平均が完全な0にならないのは、テストデータ自身の平均と標準偏差ではなく、学習データの統計量を使って変換しているためです。

| 項目 | 結果 |
| --- | ---: |
| 学習データ数 | 240 |
| テストデータ数 | 60 |
| Train Accuracy | 97.92% |
| Test Accuracy | 95.00% |
| 最終Test Loss | 0.083938 |

左が標準化前、右が標準化後です。標準化前は`x2`の値だけが大きくなっていますが、標準化後は`x1`と`x2`が比較しやすい範囲になります。

![標準化前後のデータ](24_standardization.png)

![標準化後の学習結果](24_metrics.png)

## 確認するポイント

- 標準化は特徴量ごとに行う。
- 学習データの標準化後の平均は0付近になる。
- 学習データの標準化後の標準偏差は1付近になる。
- テストデータにも学習データの平均と標準偏差を使用する。
- 標準化しても、各データの正解ラベルは変わらない。

## 標準化の有無を公平に比較する

標準化の効果を確認するときは、標準化以外の条件をそろえます。`25_compare_standardization.py`では、次の条件を共通にします。

- 学習データとテストデータ
- モデルの構造
- モデルの初期パラメータ
- ミニバッチの順序
- Optimizerと学習率
- エポック数

変更するのは、モデルへ入力する特徴量を標準化するかどうかだけです。

```text
同じ学習データ
├─ 元の尺度のまま       → モデルA
└─ 標準化して入力       → モデルB

モデルAとモデルBは同じ初期パラメータから学習開始
```

同じ初期パラメータを使うため、最初のモデルの`state_dict`を保存して両方へ読み込みます。

```python
initial_model = MulticlassClassifier()
initial_state = deepcopy(initial_model.state_dict())

model = MulticlassClassifier()
model.load_state_dict(initial_state)
```

### 実行方法

```powershell
python .\10_data_preprocessing\25_compare_standardization.py
```

この結果は、今回のデータ、モデル、Adam、学習率などの条件に対する結果です。標準化が常に精度を上げることを示すものではありません。

### 確認済み実行結果

| 条件 | Epoch 0 Test Accuracy | 最終Train Accuracy | 最終Test Accuracy | 最終Test Loss |
| --- | ---: | ---: | ---: | ---: |
| 標準化なし | 60.00% | 97.50% | 98.33% | 0.049395 |
| 標準化あり | 95.00% | 97.92% | 95.00% | 0.081132 |

標準化ありは最初のエポックからTest Accuracyが95.00%となり、標準化なしの60.00%より速く学習が進みました。一方、この条件での最終Test Accuracyは標準化なしのほうが高くなりました。

この結果から確認できるのは、次の2点です。

- 標準化によって学習初期の進み方が改善する場合がある。
- 標準化によって最終精度が必ず高くなるわけではない。

最終的な採用判断では、複数の乱数、学習率、Validation Lossなども含めて比較します。

![標準化なし・ありの比較](25_standardization_comparison.png)

## Min-Max Scaling

Min-Max Scalingは、特徴量ごとの最小値を0、最大値を1に変換する方法です。

```text
変換後の値 = (元の値 - 最小値) / (最大値 - 最小値)
```

```python
train_min = x_train.min(dim=0).values
train_max = x_train.max(dim=0).values
train_range = train_max - train_min

x_train_scaled = (x_train - train_min) / train_range
x_test_scaled = (x_test - train_min) / train_range
```

標準化との違いは次のとおりです。

| 方法 | 使用する値 | 学習データの変換結果 |
| --- | --- | --- |
| 標準化 | 平均、標準偏差 | 平均0、標準偏差1付近 |
| Min-Max Scaling | 最小値、最大値 | 最小値0、最大値1 |

Min-Max Scalingでも、テストデータには学習データの`train_min`と`train_max`を使用します。

テストデータには、学習データの最小値より小さい値や最大値より大きい値が含まれることがあります。その場合、変換後の値が0未満または1より大きくなることがあります。これは異常ではありません。

### 実行方法

```powershell
python .\10_data_preprocessing\26_minmax_scaling.py
```

### 確認するポイント

- 最小値と最大値は特徴量ごとに計算する。
- 学習データの変換後の範囲は0〜1になる。
- テストデータにも学習データの最小値と最大値を使用する。
- 最大値と最小値が同じ特徴量は、0で割ることになるためそのまま変換できない。

### 確認済み実行結果

```text
変換後の学習データ
最小値 = [0.0, 0.0]
最大値 = [1.0, 1.0]

変換後のテストデータ
最小値 = [0.1108, 0.0702]
最大値 = [1.0277, 0.9869]
```

テストデータの`x1`最大値は1.0277です。学習データの最大値を超えるテストデータが含まれていたため、変換後も1を少し超えています。

| 項目 | 結果 |
| --- | ---: |
| 学習データ数 | 240 |
| テストデータ数 | 60 |
| Train Accuracy | 97.08% |
| Test Accuracy | 96.67% |
| 最終Test Loss | 0.070040 |

![Min-Max Scaling前後のデータ](26_minmax_scaling.png)

![Min-Max Scaling後の学習結果](26_metrics.png)

## 欠損値の補完

実際のデータでは、測定漏れや未入力によって一部の値が欠けることがあります。PyTorchでは、欠損した数値を`NaN`で表現できます。

ニューラルネットワークへ`NaN`をそのまま入力すると、その後の計算結果やLossも`NaN`になる可能性があります。そのため、学習前に欠損値を処理します。

`27_missing_values.py`では、約10%の特徴量を意図的に`NaN`へ変更し、特徴量ごとの平均で補完します。

```python
train_fill_values = torch.nanmean(x_train_missing, dim=0)
```

`torch.nanmean`は、`NaN`を平均計算から除外します。

```python
def fill_missing_values(features, fill_values):
    missing_mask = torch.isnan(features)
    return torch.where(missing_mask, fill_values, features)
```

| 処理 | 役割 |
| --- | --- |
| `torch.isnan(features)` | `NaN`の位置を`True`にする |
| `torch.where(...)` | `True`の位置を補完値で置き換える |
| `torch.nanmean(...)` | `NaN`を除外して平均を計算する |

テストデータの欠損値にも、学習データから求めた`train_fill_values`を使用します。

```text
学習データ
   ↓ NaNを除いて列平均を計算
train_fill_values
   ├─ 学習データの欠損値を補完
   └─ テストデータの欠損値も補完
```

### 実行方法

```powershell
python .\10_data_preprocessing\27_missing_values.py
```

### 注意点

- 平均による補完は基本的な方法の1つであり、常に最適とは限らない。
- 外れ値が多い場合は中央値による補完も候補になる。
- 正解ラベルが欠損している場合は、特徴量と同じ方法で安易に補完しない。
- 欠損そのものに意味がある場合は、欠損の有無を別の特徴量として追加する方法もある。

### 確認済み実行結果

```text
学習データの欠損数       = [33, 22]
テストデータの欠損数     = [12, 4]
学習データから求めた平均 = [-0.0433, -0.1821]

補完後の学習データNaN数 = 0
補完後のテストデータNaN数 = 0
```

| 項目 | 結果 |
| --- | ---: |
| Train Accuracy | 93.75% |
| Test Accuracy | 85.00% |
| 最終Test Loss | 0.269588 |

平均補完によって学習できるデータになりましたが、補完値は失われた本来の値そのものではありません。欠損が増えるほど元の情報が失われるため、精度が下がる場合があります。

![平均補完後の学習結果](27_metrics.png)

## カテゴリ特徴量のOne-hot Encoding

ニューラルネットワークには、`category_A`や`category_B`といった文字列をそのまま入力できません。数値へ変換する必要があります。

カテゴリへ単純に0、1、2を割り当ててモデルへ入力すると、モデルには次のような大小関係があるように見えます。

```text
category_A = 0
category_B = 1
category_C = 2

category_C > category_B > category_A
```

順序を持たないカテゴリでは、この大小関係に意味はありません。One-hot Encodingでは、カテゴリごとに独立した列を作ります。

```text
category_A → [1, 0, 0]
category_B → [0, 1, 0]
category_C → [0, 0, 1]
```

PyTorchでは`one_hot`で変換できます。

```python
category_one_hot = F.one_hot(
    category_ids,
    num_classes=3,
).float()
```

その後、数値特徴量とOne-hot特徴量を横方向に結合します。

```python
x = torch.cat(
    [numerical_feature, category_one_hot],
    dim=1,
)
```

```text
数値特徴量1個   ：[数値]
カテゴリ特徴量  ：[A, B, C]
結合後          ：[数値, A, B, C]
```

入力特徴量は合計4個になるため、モデルの最初の層は`nn.Linear(4, 8)`です。

```python
self.net = nn.Sequential(
    nn.Linear(4, 8),
    nn.ReLU(),
    nn.Linear(8, 1),
)
```

### 実行方法

```powershell
python .\10_data_preprocessing\28_categorical_encoding.py
```

### 注意点

- One-hot Encodingは、都道府県名や色など、順序を持たないカテゴリに使える。
- 小・中・大のように明確な順序を持つカテゴリは、順序を考慮した別の表現も検討する。
- 学習時に存在しなかった未知カテゴリを、推論時にどう扱うか事前に決める必要がある。
- カテゴリ数が非常に多い場合、One-hot表現の列数も多くなる。

### 確認済み実行結果

```text
category_A → [1, 0, 0]
category_B → [0, 1, 0]
category_C → [0, 0, 1]

数値特徴量のshape   = (300, 1)
One-hotのshape     = (300, 3)
結合後の入力shape = (300, 4)
```

最初の入力は次のようになりました。

```text
[0.0145, 1.0000, 0.0000, 0.0000]
   ↑       └──── category_AのOne-hot ────┘
数値特徴量
```

| 項目 | 結果 |
| --- | ---: |
| 学習データ数 | 240 |
| テストデータ数 | 60 |
| Train Accuracy | 94.17% |
| Test Accuracy | 95.00% |
| 最終Test Loss | 0.155846 |

![One-hot Encodingを使用した学習結果](28_metrics.png)
