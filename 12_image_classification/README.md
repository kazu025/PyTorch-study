# 画像分類とCNN

画像をTensorとして扱い、畳み込みニューラルネットワーク（CNN）で画像の特徴を取り出して分類する方法を学びます。

[プロジェクトのREADME](../README.md) / [前の章：モデルの評価](../11_model_evaluation/README.md)

## ファイルと学習内容

| ファイル | 内容 |
| --- | --- |
| [34_convolution_basics.py](34_convolution_basics.py) | Conv2dによる畳み込みと特徴マップ |
| [35_relu_pooling.py](35_relu_pooling.py) | ReLUとMaxPool2dによる特徴マップの変換 |
| [36_simple_cnn.py](36_simple_cnn.py) | CNNを学習し、縦線と横線を分類する |
| [37_cnn_feature_maps.py](37_cnn_feature_maps.py) | 学習前後の特徴マップを比べる |
| [38_two_conv_layers.py](38_two_conv_layers.py) | 特徴マップを次の畳み込み層へ渡す |
| [39_translation_augmentation.py](39_translation_augmentation.py) | 線の位置をずらすデータ拡張 |
| [40_compare_cnn_depth.py](40_compare_cnn_depth.py) | 同じ画像で畳み込み1層と2層を比べる |
| [convolution_and_features.md](convolution_and_features.md) | 従来の特徴量と画像の畳み込みによる特徴抽出の整理 |

## 34番：畳み込みの基本

通常の全結合層`Linear`は、入力された数値全体を使って計算します。`Conv2d`は小さなフィルタを画像上で少しずつ移動させ、線や境界などの局所的な特徴を調べます。

画像は、`Conv2d`へ次の4次元Tensorとして渡します。

```text
(バッチ数, チャンネル数, 高さ, 幅)
```

34番の入力画像は、白黒画像1枚、チャンネル数1、高さ8、幅8なので、形状は次のとおりです。

```text
torch.Size([1, 1, 8, 8])
```

使用する畳み込み層です。

```python
nn.Conv2d(
    in_channels=1,
    out_channels=1,
    kernel_size=3,
    padding=1,
    bias=False,
)
```

今回は学習を行わず、縦方向の境界を検出する3×3フィルタを手動で設定します。

```text
-1  0  1
-1  0  1
-1  0  1
```

入力画像にフィルタを適用した結果を特徴マップと呼びます。反応が大きい位置を見ることで、画像のどこに縦方向の境界があるか確認できます。

中央の黒から白へ変わる部分では正の値、画像右端の白から`padding`の0へ変わる部分では負の値が現れます。正負は境界の向きが反対であることを表します。

## 実行方法

リポジトリのルートから実行します。

```powershell
python .\12_image_classification\34_convolution_basics.py
```

![畳み込みの結果](34_convolution.png)

## 35番：ReLUとPooling

CNNでは、畳み込みの後に活性化関数とPoolingを組み合わせることがあります。

```text
画像
  ↓ Conv2d
特徴マップ
  ↓ ReLU
負の値を0にする
  ↓ MaxPool2d
領域内の最大値を残してサイズを小さくする
```

ReLUは、正の値をそのまま残し、負の値を0に変換します。

```text
ReLU(-3) = 0
ReLU( 0) = 0
ReLU( 3) = 3
```

今回の`MaxPool2d`は2×2の領域ごとに最大値を1個選びます。

```python
nn.MaxPool2d(
    kernel_size=2,
    stride=2,
)
```

高さと幅は次のように変化します。

```text
Input   : 8×8
Conv2d  : 8×8
ReLU    : 8×8
MaxPool : 4×4
```

Poolingによって位置情報は粗くなりますが、強く反応した特徴を残しながらデータ量を小さくできます。

```powershell
python .\12_image_classification\35_relu_pooling.py
```

![ReLUとPooling](35_relu_pooling.png)

## 36番：小さなCNNで縦線と横線を分類する

8×8の画像に線を描き、縦線をクラス0、横線をクラス1とします。線の位置と画素のノイズを変えた画像を、訓練用とテスト用に別々に生成します。

```text
Conv2d     (N, 1, 8, 8) → (N, 4, 8, 8)
ReLU       (N, 4, 8, 8) → (N, 4, 8, 8)
MaxPool2d  (N, 4, 8, 8) → (N, 4, 4, 4)
Flatten    (N, 4, 4, 4) → (N, 64)
Linear     (N, 64)      → (N, 2)
```

`N`は画像枚数です。最後の2つの値は各クラスのlogitです。学習時は`CrossEntropyLoss`にそのまま渡し、評価時は`argmax(dim=1)`で予測クラスを選びます。

35番で手動設定したフィルタに相当する重みを、36番では`loss.backward()`で求めた勾配を使って`optimizer.step()`で更新します。実行すると先頭の3×3フィルタの学習前後を比較できます。

```powershell
python .\12_image_classification\36_simple_cnn.py
```

## 37番：学習前後の特徴マップ

36番と同じ構成のCNNを学習し、同じテスト画像2枚に対する`Conv2d`の出力を学習前後で比べます。出力の形は`[2, 4, 8, 8]`で、画像1枚あたり4つの特徴マップがあります。`maps[画像番号, チャンネル番号]`で1枚を取り出せます。

特徴マップはReLUやPoolingを適用する前の値です。共通の色スケールで、負の反応は青、0付近はグレー、正の反応は赤で表示します。

```powershell
python .\12_image_classification\37_cnn_feature_maps.py
```

![縦線と横線に対する学習前後の特徴マップ](37_cnn_feature_maps.png)

## 38番：畳み込みを2段に重ねる

36番と同じ縦線・横線の画像を使います。1段目が作った4チャンネルを2段目へ渡し、2段目が8チャンネルを作ります。

```text
入力                     (1, 1, 8, 8)
1段目のConv2dとReLU      (1, 4, 8, 8)
1段目のMaxPool2d         (1, 4, 4, 4)
2段目のConv2dとReLU      (1, 8, 4, 4)
2段目のMaxPool2d         (1, 8, 2, 2)
Flatten                  (1, 32)
Linear                   (1, 2)
```

2段目の重みの形は`(8, 4, 3, 3)`です。出力チャンネル1枚を作るために、入力4チャンネルそれぞれに3×3の重みを適用し、その結果を足し合わせてバイアスを加えます。

```powershell
python .\12_image_classification\38_two_conv_layers.py
```

## 39番：線をずらすデータ拡張

縦線・横線の位置をずらし、同じラベルで学習させます。拡張なしでは位置2だけ、拡張ありでは位置2～5を訓練に使います。画像の枚数、ノイズ、モデルの初期値、ミニバッチの順序をそろえ、位置5の別に作ったテスト画像で比較します。位置5は拡張ありの訓練画像にも現れます。

`torch.roll()`で高さと幅の方向へ画像を移動します。画像の端を越えた画素は反対側へ回り込みます。今回は線の位置を2～5の範囲に収め、線を移動した後にノイズを加えています。

```powershell
python .\12_image_classification\39_translation_augmentation.py
```

## 40番：畳み込み1層と2層を比べる

36番の1段構成と38番の2段構成を、同じ訓練画像256枚とテスト画像64枚で比べます。1段目の初期値、ミニバッチの順序、学習率と学習回数をそろえ、パラメータ数と正解率を表示します。

2段構成では、畳み込みに加えて2回目のReLUとPoolingも入り、分類層に渡す特徴の数が変わります。この比較では、それぞれの構成全体の結果を見ます。

```powershell
python .\12_image_classification\40_compare_cnn_depth.py
```
