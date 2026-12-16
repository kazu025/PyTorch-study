"""37_cnn_feature_maps.py

同じ画像を使って、CNNの学習前後の特徴マップを比べる。
"""

from importlib import import_module
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ファイル名が数字で始まる36番から、画像生成の関数を読み込む。
create_dataset = import_module("36_simple_cnn").create_dataset


def main():
    torch.manual_seed(0)
    torch.set_num_threads(1)

    x_train, y_train = create_dataset(samples_per_class=128)
    x_test, y_test = create_dataset(samples_per_class=32)
    train_loader = DataLoader(
        TensorDataset(x_train, y_train), batch_size=32, shuffle=True
    )

    # 36番と同じ構成。Conv2dは1枚の画像から4枚の特徴マップを作る。
    model = nn.Sequential(
        nn.Conv2d(1, 4, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2),
        nn.Flatten(),
        nn.Linear(4 * 4 * 4, 2),
    )
    convolution = model[0]

    # テスト画像から縦線と横線を1枚ずつ選ぶ。
    vertical_index = torch.where(y_test == 0)[0][0].item()
    horizontal_index = torch.where(y_test == 1)[0][0].item()
    examples = x_test[[vertical_index, horizontal_index]]

    # 学習前のConv2dの出力を保存する。ReLUやPoolingの前を見る。
    with torch.no_grad():
        maps_before = convolution(examples)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    model.train()
    for _ in range(12):
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        maps_after = convolution(examples)
        predictions = model(examples).argmax(dim=1)

    print(f"Input shape: {examples.shape}")
    print(f"Feature map shape: {maps_after.shape}")
    print(f"Predictions (vertical, horizontal): {predictions.tolist()}")

    # 学習前後で同じ色の範囲を使う。0が色の中央になる。
    color_limit = max(maps_before.abs().max().item(), maps_after.abs().max().item())
    fig, axes = plt.subplots(4, 5, figsize=(10, 8), layout="constrained")
    axes[0, 0].set_title("Input")
    for channel in range(4):
        axes[0, channel + 1].set_title(f"Channel {channel}")

    for image_index, name in enumerate(("Vertical", "Horizontal")):
        for stage_index, (stage, maps) in enumerate(
            (("Before", maps_before), ("After", maps_after))
        ):
            row = image_index * 2 + stage_index
            axes[row, 0].imshow(examples[image_index, 0], cmap="gray", vmin=0, vmax=1)
            axes[row, 0].set_ylabel(f"{name}\n{stage}")
            for channel in range(4):
                panel = axes[row, channel + 1].imshow(
                    maps[image_index, channel],
                    cmap="coolwarm",
                    vmin=-color_limit,
                    vmax=color_limit,
                )

    for axis in axes.flat:
        axis.set_xticks([])
        axis.set_yticks([])

    fig.colorbar(panel, ax=axes[:, 1:].ravel().tolist(), label="Conv2d output")
    output_path = Path(__file__).resolve().with_name("37_cnn_feature_maps.png")
    fig.savefig(output_path, dpi=150)
    print(f"Saved: {output_path}")
    plt.show()


if __name__ == "__main__":
    main()
