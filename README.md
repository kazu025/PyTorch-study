# PyTorch 学習ノート

PyTorchの学習用サンプルと実行結果をまとめるリポジトリです。Tensorの基本から、ニューラルネットワークの学習、モデルの保存・推論、汎化性能、分類、ミニバッチ学習、データの前処理、モデルの評価へ順に進みます。

## 学習内容

01から11の順に進めます。各章のREADMEに、サンプルの説明と実行方法をまとめています。

損失関数、最適化手法、学習・検証・評価の共通した流れは、[PyTorchの損失関数・最適化手法・学習と評価](training_and_evaluation.md)にまとめています。

| ディレクトリ | 内容 |
| --- | --- |
| [01_tensor_basic](01_tensor_basic/README.md) | Tensorの生成、基本操作、行列演算、形状変換 |
| [02_autograd](02_autograd/README.md) | 自動微分、1変数の微分、複数変数の偏微分 |
| [03_optimization](03_optimization/README.md) | 勾配降下法、学習率、勾配の初期化 |
| [04_linear_regression](04_linear_regression/README.md) | 重み・バイアスの学習、MSE、SGD、`nn.Linear` |
| [05_neural_network](05_neural_network/README.md) | 隠れ層とReLU、`nn.Sequential`、`nn.Module` |
| [06_model_inference](06_model_inference/README.md) | モデルの保存・読み込み、学習と推論の分離、予測の可視化 |
| [07_generalization](07_generalization/README.md) | 過学習、Early Stopping、Weight Decay、Dropout、モデル容量 |
| [08_classification](08_classification/README.md) | 二値・多クラス分類、Sigmoid、Softmax、BCE、Cross Entropy |
| [09_data_loading](09_data_loading/README.md) | TensorDataset、DataLoader、ミニバッチ学習、データのシャッフル |
| [10_data_preprocessing](10_data_preprocessing/README.md) | 標準化、Min-Max Scaling、欠損値補完、One-hot Encoding |
| [11_model_evaluation](11_model_evaluation/README.md) | Accuracy、Precision、Recall、F1 Score、混同行列 |

## ディレクトリ構成

```text
010-Pytorch/
├── 01_tensor_basic/
├── 02_autograd/
├── 03_optimization/
├── 04_linear_regression/
├── 05_neural_network/
├── 06_model_inference/
│   └── 11_train_inference/
├── 07_generalization/
├── 08_classification/
├── 09_data_loading/
├── 10_data_preprocessing/
├── 11_model_evaluation/
└── 12_image_classification/
```

## 学習の流れ

1. Tensorの生成、演算、形状変換を理解する。
2. Autogradで勾配と偏微分を計算する。
3. 勾配降下法でパラメータを更新する。
4. 線形回帰で損失関数とオプティマイザを使う。
5. 隠れ層と活性化関数を持つニューラルネットワークを構築する。
6. 学習済みパラメータを保存し、別のプログラムで推論する。
7. 検証データを使って過学習を確認し、Early Stopping、Weight Decay、Dropout、モデル容量の調整を試す。
8. Logitと確率の関係を理解し、二値分類と多クラス分類を学習・評価する。
9. DatasetとDataLoaderを使い、データをミニバッチ単位で学習する。
10. 数値・欠損値・カテゴリを、モデルが学習しやすい形式へ前処理する。
11. Accuracy以外の評価指標と混同行列を使い、分類結果を詳しく確認する。
12. CNNの畳み込み処理を使い、画像から局所的な特徴を取り出す。

## 実行環境

Python、PyTorch、Matplotlibを使用します。以下はWindowsのPowerShellでの操作例です。

```powershell
cd F:\010-Pytorch
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

すでに仮想環境がある場合は、作成を省略して有効化します。`requirements.txt` はライブラリのバージョンを固定していません。

## 実行例

コマンドはリポジトリのルートから実行します。

```powershell
python .\01_tensor_basic\01_create_tensor.py
python .\06_model_inference\11_train_inference\train.py
python .\06_model_inference\11_train_inference\predict.py
python .\07_generalization\15_early_stopping.py
python .\08_classification\19_binary_classification.py
python .\09_data_loading\21_minibatch_training.py
python .\10_data_preprocessing\24_feature_standardization.py
python .\11_model_evaluation\29_binary_classification_metrics.py
python .\11_model_evaluation\30_classification_threshold.py
python .\11_model_evaluation\31_roc_curve_auc.py
python .\11_model_evaluation\32_multiclass_classification_metrics.py
python .\11_model_evaluation\33_k_fold_cross_validation.py
python .\12_image_classification\34_convolution_basics.py
python .\12_image_classification\35_relu_pooling.py
python .\12_image_classification\36_simple_cnn.py
python .\12_image_classification\37_cnn_feature_maps.py
python .\12_image_classification\38_two_conv_layers.py
python .\12_image_classification\39_translation_augmentation.py
python .\12_image_classification\40_compare_cnn_depth.py
```

各章の実行順序と確認済み結果は、それぞれのREADMEを参照してください。

## 結果の読み方

- 掲載する数値は、各章で確認した実行結果です。環境や設定の変更により値が変わる場合があります。
- 学習損失が小さくても、未知のデータや学習範囲外の入力に対する精度が高いとは限りません。
- オプティマイザや正則化の比較結果は実験条件に依存します。

## Gitで管理するもの

Pythonソース、READMEなどの学習ノート、文書で参照する画像を登録します。再生成できる学習済みパラメータ、仮想環境、キャッシュは原則として除外します。

```gitignore
.venv/
__pycache__/
*.py[cod]
model.pth
```

学習済みモデルそのものを配布する場合は、サイズと用途に応じて管理方法を別途決めます。画像はREADMEの相対参照先と合わせて登録してください。
