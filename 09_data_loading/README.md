# データの読み込みとミニバッチ学習

`TensorDataset` と `DataLoader` を使い、学習データを小さなまとまりに分けて学習する方法を学びます。

[プロジェクトのREADME](../README.md) / [前の章：分類](../08_classification/README.md)

## ファイルと学習内容

| ファイル | 内容 |
| --- | --- |
| [21_minibatch_training.py](21_minibatch_training.py) | `TensorDataset`、`DataLoader`、`batch_size`、`shuffle`、ミニバッチ学習 |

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

## 学習のポイント

- `Dataset` は入力と正解ラベルを1組のデータとして管理する。
- `DataLoader` はデータをミニバッチ単位で取り出す。
- 1エポックは、学習データを一通り使用するまでの処理を指す。
- ミニバッチ学習では、1エポック中に複数回パラメータを更新する。
- `shuffle=True` により、毎回同じ順序で学習することを避けられる。
- テストデータは学習用の `DataLoader` に入れず、パラメータ更新にも使わない。
