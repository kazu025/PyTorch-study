# 学習と推論の分離・評価

`y = x²` の近似を通して、モデル定義、学習、保存、推論を分離し、予測精度・汎化・過学習を確認するサンプルです。

[上位ディレクトリ](../README.md) / [SGDとAdamの比較](compare_optimizers.md)

## ファイルと学習順序

| ファイル | 内容 |
| --- | --- |
| [model.py](model.py) | 共通のモデル定義：入力1 → 隠れ層16（ReLU）→ 出力1 |
| [train.py](train.py) | 学習と `state_dict` の保存 |
| [predict.py](predict.py) | 保存したパラメータの読み込みと推論 |
| [12_plot_prediction.py](12_plot_prediction.py) | 正解と予測の可視化、MSE・MAEの確認 |
| [13_train_test_split.py](13_train_test_split.py) | 学習・テスト分割、範囲外の予測、パラメータ数の確認 |
| [13_compare_optimizers.py](13_compare_optimizers.py) | SGDとAdamの比較 |
| [14_overfitting.py](14_overfitting.py) | 学習損失と検証損失、最良時点と最終時点の比較 |

`13_` で始まる2ファイルは別の実験です。既存のファイル名を維持しています。

## 実行方法

PyTorchとMatplotlibを利用できるPython環境で、リポジトリのルート `F:\010-Pytorch` から順に実行します。

```powershell
python .\06_model_inference\11_train_inference\train.py
python .\06_model_inference\11_train_inference\predict.py
python .\06_model_inference\11_train_inference\12_plot_prediction.py
python .\06_model_inference\11_train_inference\13_train_test_split.py
python .\06_model_inference\11_train_inference\13_compare_optimizers.py
python .\06_model_inference\11_train_inference\14_overfitting.py
```

`train.py` は自身と同じディレクトリに `model.pth` を保存します。`predict.py` と `12_plot_prediction.py` の実行前に学習を済ませてください。比較実験の詳細は [compare_optimizers.md](compare_optimizers.md) を参照してください。

## 学習と推論の要点

- `model.py` の `NeuralNetwork` を学習側と推論側で共用します。パラメータの読み込みには同じモデル構造が必要です。
- 学習では順伝播で損失を求め、`optimizer.zero_grad()` → `loss.backward()` → `optimizer.step()` の順に勾配を初期化・計算し、パラメータを更新します。
- `torch.save(model.state_dict(), ...)` で学習済みパラメータを保存し、`load_state_dict()` で新しいモデルに設定します。
- 推論では `model.eval()` と `torch.no_grad()` を使います。評価モードへの切り替えと勾配計算の無効化は別の操作です。

基本モデルのパラメータ数は `16 + 16 + 16 + 1 = 49` 個です。`train.py` は `[-2, 2]` の100点、MSE、Adam（学習率0.01）、2000回の学習を使用します。

## 確認済み実行結果

以下は既存の実行ログです。今回の文書改訂ではPythonプログラムを再実行していません。環境や実装の変更により値が変わる場合があります。

### 予測の可視化

| 指標 | 値 |
| --- | ---: |
| MSE | 0.000478 |
| MAE | 0.017180 |

MSEは誤差の二乗の平均、MAEは誤差の絶対値の平均です。

### 学習・テスト分割

100点を学習80点・テスト20点に分割した実行結果です。

| 指標 | 値 |
| --- | ---: |
| Train MSE | 0.000141 |
| Test MSE | 0.000494 |

| 学習範囲外の入力 x | 予測 | 正解 x² |
| ---: | ---: | ---: |
| 3.0 | 7.4469 | 9.0000 |
| 4.0 | 10.9413 | 16.0000 |
| 5.0 | 14.4583 | 25.0000 |

学習範囲内で誤差が小さくても、範囲外への外挿が正確とは限りません。

### オプティマイザ比較

| オプティマイザ | 最終表示Loss |
| --- | ---: |
| SGD | 0.026587 |
| Adam | 0.000494 |

この条件ではAdamの損失が小さくなりました。詳細と比較条件は [比較ノート](compare_optimizers.md) にまとめています。

### 過学習

| 項目 | 値 |
| --- | ---: |
| 最良Epoch（ログ表記） | 21 |
| 最良Validation | 0.044558 |
| 最終Validation（epoch=4999） | 0.132165 |

最終時点の学習損失は表示上 `0.000000` ですが、検証損失は最良時点より大きくなっています。学習データへの適合だけでモデルを選ばず、検証損失が最小となる時点を確認します。表示のゼロは丸めによるもので、厳密なゼロを意味しません。

![学習損失と検証損失](14_loss.png)

![最良モデルと最終モデルの予測比較](14_prediction.png)

画像はこのREADMEと同じディレクトリに配置します。元資料の画像参照名を維持しています。

## 学習のつながり

隠れ層とReLU → `nn.Module` によるモデル定義 → 保存・読み込み → 学習と推論の分離 → 可視化 → データ分割 → 更新方法の比較 → 過学習の確認、の順に理解を深めます。

学習と推論を分ける構成は実際のアプリケーションにも使えます。STM32などのマイコンへの展開には、別途モデル変換や対応する推論ランタイムが必要です。
