"""
34_convolution_basics.py

小さな白黒画像に畳み込みフィルタを適用し、特徴マップを確認する例。

目的:
    1. Conv2dへ渡すTensorの形を理解する
    2. 3×3フィルタが画像の一部分ずつを調べることを確認する
    3. 縦方向の境界を検出する特徴マップを表示する
"""

from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn


# -----------------------------------
# 1. 出力先
# -----------------------------------
output_dir = Path(__file__).resolve().parent


# -----------------------------------
# 2. 8×8の白黒画像を作成
# -----------------------------------
# 左半分を0、右半分を1にして、中央に縦方向の境界を作る。
image_2d = torch.zeros(8, 8)
image_2d[:, 4:] = 1.0

print("=== 元画像（2次元） ===")
print(image_2d)
print(f"shape = {image_2d.shape}")


# -----------------------------------
# 3. Conv2d用の4次元Tensorに変形
# -----------------------------------
# Conv2dへの入力は次の4次元にする。
# (バッチ数, チャンネル数, 高さ, 幅)
image = image_2d.unsqueeze(0).unsqueeze(0)

print("\n=== Conv2dへ渡す画像（4次元） ===")
print(f"shape = {image.shape}")
print("(batch, channel, height, width) = (1, 1, 8, 8)")


# -----------------------------------
# 4. 3×3の畳み込み層を作成
# -----------------------------------
# Conv2d(1, 1, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1), bias=False)
convolution = nn.Conv2d(
    in_channels=1,          # 入力画像のチャンネル数 白黒画像 1
    out_channels=1,         # 使用するフィルタ数 
    kernel_size=3,          # 3 x 3のフィルタを使用
    padding=1,
    bias=False,
)

# -----------------------------------
# 5. 縦方向の境界を検出するフィルタを設定
# -----------------------------------
# 左の値と右の値の事態を調べる
vertical_edge_kernel = torch.tensor(
    [
        [-1.0, 0.0, 1.0],
        [-1.0, 0.0, 1.0],
        [-1.0, 0.0, 1.0],
    ]
)

# Conv2dのweightは次の4次元になっている。
# (出力チャンネル数, 入力チャンネル数, 高さ, 幅)
# -------------------------------------------------------------
# Conv2dへフィルタを設定する
# Conv2d.weightは学習により更新される。
# 今回は学習を行わず、作成したフィルタを手動でd設定
with torch.no_grad():
    convolution.weight[0, 0] = vertical_edge_kernel

print("\n=== 畳み込みフィルタ ===")
print(convolution.weight[0, 0])
print(f"weight shape = {convolution.weight.shape}") # torch.Size([1, 1, 3, 3])

# -----------------------------------
# 6. 畳み込みを実行
# -----------------------------------
with torch.no_grad():
    feature_map = convolution(image)

feature_map_2d = feature_map[0, 0]

print("\n=== 特徴マップ ===")
print(feature_map_2d)
print(f"shape = {feature_map.shape}")

# -----------------------------------
# 7. 元画像、フィルタ、特徴マップを表示
# -----------------------------------
fig, axes = plt.subplots(1, 3, figsize=(12, 4))

axes[0].imshow(image_2d.numpy(), cmap="gray", vmin=0, vmax=1)
axes[0].set_title("Input Image")

axes[1].imshow(vertical_edge_kernel.numpy(), cmap="coolwarm")
axes[1].set_title("3 x 3 Kernel")

axes[2].imshow(feature_map_2d.numpy(), cmap="coolwarm")
axes[2].set_title("Feature Map")

for axis in axes:
    axis.set_xticks([])
    axis.set_yticks([])

fig.tight_layout()
fig.savefig(output_dir / "34_convolution.png", dpi=150)
plt.show()
