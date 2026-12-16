"""
35_relu_pooling.py

畳み込み後の特徴マップへReLUとMaxPool2dを適用する例。
(34のプログラムに、`ReLU`と`MaxPool2d`を追加したもの)
目的:
    1. ReLUが負の値を0に変換することを確認する
    2. MaxPool2dが領域内の最大値を残すことを確認する
    3. Poolingによって高さと幅が小さくなることを確認する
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
image_2d = torch.zeros(8, 8)
image_2d[:, 4:] = 1.0

# Conv2d用に、(batch, channel, height, width)の4次元にする。
image = image_2d.unsqueeze(0).unsqueeze(0)


# -----------------------------------
# 3. 畳み込み、ReLU、Poolingを作成
# -----------------------------------
convolution = nn.Conv2d(
    in_channels=1,
    out_channels=1,
    kernel_size=3,
    padding=1,
    bias=False,
)
# ReLU=max(0, x)を作る
relu = nn.ReLU()
# Poolingを作る
pooling = nn.MaxPool2d(
    kernel_size=2,  # 2 x 2 の領域を見てその最大値だけを残す。
    stride=2,       # 2マスずつ移動
)


# -----------------------------------
# 4. 縦方向の境界を検出するフィルタを設定
# -----------------------------------
vertical_edge_kernel = torch.tensor(
    [
        [-1.0, 0.0, 1.0],
        [-1.0, 0.0, 1.0],
        [-1.0, 0.0, 1.0],
    ]
)

with torch.no_grad():
    convolution.weight[0, 0] = vertical_edge_kernel

# -----------------------------------
# 5. Conv2d(畳み込み)、ReLU、MaxPool2dを順番に実行
# -----------------------------------
with torch.no_grad():
    convolved = convolution(image)
    activated = relu(convolved)
    pooled = pooling(activated)

# -----------------------------------
# 6. 各処理の形と値を確認
# -----------------------------------
print("=== Tensorの形状 ===")
print(f"Input   = {image.shape}")
print(f"Conv2d  = {convolved.shape}")
print(f"ReLU    = {activated.shape}")
print(f"MaxPool = {pooled.shape}")

print("\n=== Conv2dの出力 ===")
print(convolved[0, 0])

print("\n=== ReLUの出力 ===")
print(activated[0, 0])

print("\n=== MaxPool2dの出力 ===")
print(pooled[0, 0])


# -----------------------------------
# 7. 各処理の結果を表示
# -----------------------------------
fig, axes = plt.subplots(1, 4, figsize=(15, 4))

axes[0].imshow(image_2d.numpy(), cmap="gray", vmin=0, vmax=1)
axes[0].set_title("Input 8 x 8")

axes[1].imshow(
    convolved[0, 0].numpy(),
    cmap="coolwarm",
    vmin=-3,
    vmax=3,
)
axes[1].set_title("Conv2d 8 x 8")

axes[2].imshow(
    activated[0, 0].numpy(),
    cmap="Reds",
    vmin=0,
    vmax=3,
)
axes[2].set_title("ReLU 8 x 8")

axes[3].imshow(
    pooled[0, 0].numpy(),
    cmap="Reds",
    vmin=0,
    vmax=3,
)
axes[3].set_title("MaxPool2d 4 x 4")

for axis in axes:
    axis.set_xticks([])
    axis.set_yticks([])

fig.tight_layout()
fig.savefig(output_dir / "35_relu_pooling.png", dpi=150)
plt.show()
