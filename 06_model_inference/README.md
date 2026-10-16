# モデルの保存・読み込みと推論

PyTorchで学習したモデルを保存して再利用し、学習と推論の分離、予測の可視化、基本的な評価を学びます。

## 構成

| ファイル・ディレクトリ | 内容 |
| --- | --- |
| [10_model_save_load.py](10_model_save_load.py) | モデルの保存と読み込み |
| [11_train_inference/](11_train_inference/README.md) | 学習・推論の分離、可視化、データ分割、オプティマイザ比較 |

添付資料で確認できたファイルを掲載しています。

## 進め方

1. [保存と読み込み](10_model_save_load.py) で学習済みパラメータの再利用を理解する。
2. [学習と推論](11_train_inference/README.md) を読み、`train.py` → `predict.py` の順で実行する。
3. `12_plot_prediction.py` で正解と予測を可視化する。
4. `13_train_test_split.py` で学習・テスト誤差と範囲外の予測を確認する。
5. [SGDとAdamの比較](11_train_inference/compare_optimizers.md) で更新方法の違いを確認する。

次は [07_generalization](../07_generalization/README.md) で、過学習とその対策を学びます。

## 実行例

PyTorchとMatplotlibを利用できるPython環境を用意し、リポジトリのルート `F:\010-Pytorch` から実行します。

```powershell
python .\06_model_inference\10_model_save_load.py
python .\06_model_inference\11_train_inference\train.py
python .\06_model_inference\11_train_inference\predict.py
```

以降の実行コマンドと確認済みの数値は [11_train_inferenceのREADME](11_train_inference/README.md) を参照してください。

## 理解するポイント

- モデル構造と学習済みパラメータは分けて扱う。`state_dict` を読み込むときは対応するモデル構造を用意する。
- 学習では勾配を計算して重みを更新し、推論では保存済みの重みを使う。
- `model.eval()` と `torch.no_grad()` は役割が異なるため、推論時にそれぞれ設定する。
- 学習誤差の低下だけで判断せず、テスト・検証データで汎化を確認する。
- 学習範囲内の近似が良くても、範囲外の予測精度は保証されない。
