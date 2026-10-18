# データの読み込みとミニバッチ学習

`TensorDataset` と `DataLoader` を使い、学習データを小さなまとまりに分けて学習する方法を学びます。

[プロジェクトのREADME](../README.md) / [前の章：分類](../08_classification/README.md) / [次の章：データの前処理](../10_data_preprocessing/README.md)

## ファイルと学習内容

| ファイル | 内容 |
| --- | --- |
| [21_minibatch_training.py](21_minibatch_training.py) | `TensorDataset`、`DataLoader`、`batch_size`、`shuffle`、ミニバッチ学習 |
| [22_custom_dataset.py](22_custom_dataset.py) | `Dataset`の継承、`__len__`、`__getitem__`、自作Datasetによる学習と評価 |
| [23_csv_dataset.py](23_csv_dataset.py) | CSVの読み込み、型変換、`random_split`、ファイルから学習までの流れ |

## DatasetとDataLoader

`TensorDataset` は、入力と正解ラベルを同じ番号で取り出せる1つのデータセットにまとめます。

```python
train_dataset = TensorDataset(x_train, y_train)
```

たとえば `train_dataset[0]` からは、`x_train[0]` と `y_train[0]` の組が得られます。

`DataLoader` は、データセットから指定件数ずつデータを取り出します。

```python
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
)
```

| 設定 | 意味 |
| --- | --- |
| `batch_size=32` | 1回に最大32件を取り出す |
| `shuffle=True` | エポックごとに学習データの順序を並べ替える |

学習データは240件なので、1エポックは8バッチです。最初の7バッチは32件、最後のバッチは16件になります。

```text
32 × 7 + 16 = 240件
```

## ミニバッチごとの学習

これまでは学習データ全体からLossを計算し、1エポックに1回パラメータを更新していました。今回は、1つのバッチを取り出すたびに更新します。

```python
for batch_x, batch_y in train_loader:
    logits = model(batch_x)
    loss = criterion(logits, batch_y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

処理の順序は次のとおりです。

1. `batch_x` をモデルへ入力する。
2. `batch_y` と比較してLossを計算する。
3. 前回の勾配をゼロにする。
4. 誤差逆伝播で勾配を計算する。
5. 重みとバイアスを更新する。
6. 次のバッチへ進む。

## エポック全体のLoss

`CrossEntropyLoss` が返す値は、そのバッチ内の平均Lossです。バッチごとのデータ数を掛けて合計し、最後に学習データ数で割ると、エポック全体の平均になります。

```python
epoch_loss_sum += loss.item() * len(batch_x)
epoch_train_loss = epoch_loss_sum / len(train_dataset)
```

最後のバッチだけ16件なので、単純に8個のLossを平均せず、各バッチのデータ数を反映しています。

## 実行方法

リポジトリのルート `F:\\010-Pytorch` から実行します。

```powershell
python .\09_data_loading\21_minibatch_training.py
```

## 確認済み実行結果

| 項目 | 結果 |
| --- | ---: |
| 全データ数 | 300 |
| 学習データ数 | 240 |
| テストデータ数 | 60 |
| Batch Size | 32 |
| 1エポックのバッチ数 | 8 |
| Train Accuracy | 97.92% |
| Test Accuracy | 96.67% |
| 最終Test Loss | 0.093866 |

乱数を固定しているため、同じ環境では同じ結果を再現できます。

![ミニバッチ学習のLossとAccuracy](21_metrics.png)

背景色はモデルが予測するクラス領域です。丸印が学習データ、×印がテストデータです。

![ミニバッチ学習の決定領域](21_decision_regions.png)

## 自作Dataset

`TensorDataset`は、すでにメモリ上にあるTensorをそのまま組にするときに便利です。画像やCSVを必要なタイミングで読み込む場合や、データ1件ごとに独自の前処理を行う場合は、`Dataset`を継承したクラスを作成できます。

```python
class ClassificationDataset(Dataset):
    def __init__(self, features, labels):
        self.features = features.float()
        self.labels = labels.long()

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):
        feature = self.features[index]
        label = self.labels[index]

        return feature, label
```

3つのメソッドには次の役割があります。

| メソッド | 役割 |
| --- | --- |
| `__init__` | Datasetが使用するデータや設定を保存する |
| `__len__` | Datasetに含まれるデータ数を返す |
| `__getitem__` | 指定された番号のデータを1件返す |

`DataLoader`は、最初に`__len__`からデータ数を確認します。学習中は必要な番号を`__getitem__`へ渡し、返された1件ずつのデータをバッチにまとめます。

```text
DataLoader
   ↓ indexを指定
Dataset.__getitem__(index)
   ↓ 入力とラベルを1組返す
DataLoaderが複数件をBatchにまとめる
   ↓
モデルへ入力
```

学習用は`shuffle=True`、評価用は`shuffle=False`にしています。

```python
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False,
)
```

学習データは順番による偏りを避けるため並べ替えます。評価データはパラメータ更新を行わないため、通常は順番を固定します。

### 実行方法

```powershell
python .\09_data_loading\22_custom_dataset.py
```

### 確認済み実行結果

```text
Datasetのクラス = ClassificationDataset
学習データ数     = 240
テストデータ数   = 60
1件の入力shape   = (2,)
1件のラベルshape = ()
Batchの入力shape = (32, 2)
Batchの正解shape = (32,)
```

ラベル1件は1個の数値を持つ0次元Tensorなので、形状は`()`です。DataLoaderが32件をまとめると、ラベルの形状は`(32,)`になります。

| 項目 | 結果 |
| --- | ---: |
| Train Accuracy | 97.92% |
| Test Accuracy | 96.67% |
| 最終Test Loss | 0.097707 |

![自作Datasetによる学習のLossとAccuracy](22_metrics.png)

### 確認するポイント

- `train_dataset[0]`は、入力と正解ラベルを1組返す。
- `__getitem__`が返す入力1件の形状は`(2,)`である。
- `DataLoader`が32件をまとめると入力の形状は`(32, 2)`になる。
- 自作Datasetでも、DataLoader以降の学習処理は同じである。
- 評価用データもDataLoaderからミニバッチ単位で取り出せる。

## CSVファイルを使うDataset

`23_csv_dataset.py`では、[23_classification_data.csv](data/23_classification_data.csv)を自作Datasetで読み込みます。

CSVには、2個の特徴量と正解ラベルが保存されています。

```csv
x1,x2,label
-0.934970,-1.837947,0
-1.907829,-0.777698,0
```

`csv.DictReader`を使うと、列の位置ではなく`x1`、`x2`、`label`という列名で値を取得できます。CSVから読み込んだ値は文字列なので、特徴量は`float`、正解ラベルは`int`へ変換します。

```python
with open(file_path, newline="", encoding="utf-8") as csv_file:
    reader = csv.DictReader(csv_file)

    for row in reader:
        features.append([
            float(row["x1"]),
            float(row["x2"]),
        ])
        labels.append(int(row["label"]))
```

読み込み後、モデルへ入力できるTensorに変換します。

```python
self.features = torch.tensor(features, dtype=torch.float32)
self.labels = torch.tensor(labels, dtype=torch.long)
```

### random_split

`random_split`は、1つのDatasetを指定した件数にランダム分割します。

```python
train_dataset, test_dataset = random_split(
    dataset,
    [train_size, test_size],
    generator=torch.Generator().manual_seed(0),
)
```

`generator`の乱数を固定すると、実行するたびに同じ分割を再現できます。

### 処理の流れ

```text
CSVファイル
   ↓ csv.DictReader
Pythonの数値へ型変換
   ↓ torch.tensor
自作Dataset
   ↓ random_split
学習用Dataset・テスト用Dataset
   ↓ DataLoader
ミニバッチ学習・評価
```

### 実行方法

```powershell
python .\09_data_loading\23_csv_dataset.py
```

### 確認済み実行結果

| 項目 | 結果 |
| --- | ---: |
| CSV全データ数 | 180 |
| 学習データ数 | 144 |
| テストデータ数 | 36 |
| 1エポックのバッチ数 | 5 |
| Train Accuracy | 100.00% |
| Test Accuracy | 94.44% |
| 最終Test Loss | 0.272928 |

学習Lossは下がり続けましたが、テストLossは学習後半に上昇しました。CSVから読み込んだデータでも、学習データに適合しすぎる過学習が発生することを確認できます。

![CSV Datasetによる学習のLossとAccuracy](23_metrics.png)

## 学習のポイント

- `Dataset` は入力と正解ラベルを1組のデータとして管理する。
- 自作Datasetでは、`__len__`で件数、`__getitem__`で1件のデータを返す。
- `DataLoader` はデータをミニバッチ単位で取り出す。
- 1エポックは、学習データを一通り使用するまでの処理を指す。
- ミニバッチ学習では、1エポック中に複数回パラメータを更新する。
- `shuffle=True` により、毎回同じ順序で学習することを避けられる。
- テストデータは学習用の `DataLoader` に入れず、パラメータ更新にも使わない。
