# PyTorch 学習ノート

PyTorchの学習用サンプルと実行結果をまとめるリポジトリです。ニューラルネットワークの学習から、モデルの保存・読み込み、推論、予測精度の評価へと理解を深めます。

## 学習内容

01から06の順に進めます。各章のREADMEに、サンプルの説明と実行方法をまとめています。

| ディレクトリ | 内容 |
| --- | --- |
| [01_tensor_basic](01_tensor_basic/README.md) | Tensorの生成、基本操作、行列演算、形状変換 |
| [02_autograd](02_autograd/README.md) | 自動微分、1変数の微分、複数変数の偏微分 |
| [03_optimization](03_optimization/README.md) | 勾配降下法、学習率、勾配の初期化 |
| [04_linear_regression](04_linear_regression/README.md) | 重み・バイアスの学習、MSE、SGD、nn.Linear |
| [05_neural_network](05_neural_network/README.md) | 隠れ層とReLU、nn.Sequential、nn.Module |
| [06_model_inference](06_model_inference/README.md) | モデルの保存・読み込み、学習と推論の分離、予測の可視化、汎化・過学習の確認 |

## ディレクトリ構成

```ext
010-Pytorch/
├── 01_tensor_basic/
├── 02_autograd/
├── 03_optimization/
├── 04_linear_regression/
├── 05_neural_network/
└── 06_model_inference/
    └── 11_train_inference/
```

## モデルの保存・推論・評価

[11_train_inference](06_model_inference/11_train_inference/README.md) では、`y = x²` の近似を題材に次の内容を学びます。

1. モデル定義を学習・推論から共用する。
2. 学習済みパラメータを保存し、別のプログラムで読み込む。
3. 正解と予測を可視化し、MSE・MAEで誤差を確認する。
4. 学習データとテストデータを分け、学習範囲外の予測も確認する。
5. [SGDとAdam](06_model_inference/11_train_inference/compare_optimizers.md) の更新方法と学習結果を比較する。
6. 検証損失から過学習を確認し、最良時点と最終時点のモデルを比較する。

## 実行環境

Python、PyTorch、Matplotlibを使用します。以下はWindowsのPowerShellでの操作例です。各サンプルに必要な追加ライブラリがある場合は、その章のREADMEを参照してください。

```powershell
cd F:\010-Pytorch
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch matplotlib
```

すでに仮想環境がある場合は、作成を省略して有効化します。この例は使用バージョンやGPU環境を固定するものではありません。

## 実行例

コマンドはリポジトリのルートから実行します。

```powershell
python .\06_model_inference\11_train_inference\train.py
python .\06_model_inference\11_train_inference\predict.py
```

初めて学習する場合は、まず `python .\01_tensor_basic\01_create_tensor.py` から実行してください。上の例では、先に `train.py` で学習し、生成した `model.pth` を `predict.py` で読み込みます。詳しい実行順序と確認済み結果は [各章のREADME](06_model_inference/README.md) を参照してください。

## 結果の読み方

- 掲載する数値は、各章で確認した実行結果です。環境や設定の変更により値が変わる場合があります。
- 学習損失が小さくても、未知のデータや学習範囲外の入力に対する精度が高いとは限りません。
- オプティマイザの比較結果は実験条件に依存します。

## Gitで管理するもの

Pythonソース、READMEなどの学習ノート、文書で参照する画像を登録します。再生成できる学習済みパラメータ、仮想環境、キャッシュは原則として除外します。

ルートの `.gitignore` には、必要に応じて次の設定を追加します。

```gitignore
.venv/
__pycache__/
*.py[cod]
model.pth
```

学習済みモデルそのものを配布する場合は、サイズと用途に応じて管理方法を別途決めます。画像はREADMEの相対参照先と合わせて登録してください。

