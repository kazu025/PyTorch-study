"""39_translation_augmentation.py

訓練画像の線を平行移動し、別の位置にある線の分類精度を比較する。
クラス0は縦線、クラス1は横線。
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def create_lines(samples_per_class, position):
    # 8x8の白黒画像`samples_per_class*2`枚作成し、ノイズを載せる。
    # [画像番号, チャンネル, 高さ, 幅]の4次元テンソルを返す。
    # 1: 明るさを表すチャンネル 0:黒、1:白
    images = torch.zeros(samples_per_class * 2, 1, 8, 8)    # 8x8の白黒画像`samples_per_class*2`枚作成
    images[:samples_per_class, 0, :, position] = 1.0 # 前半128枚、列番号:positionの縦線を白くする
    images[samples_per_class:, 0, position, :] = 1.0 # 後半128枚、行番号:positionの横線を白くする
    # 画像に対する正解ラベルを作成する
    labels = torch.zeros(samples_per_class * 2, dtype=torch.long)
    labels[samples_per_class:] = 1
    return images, labels


def translate_images(images):
    translated = []
    for index, image in enumerate(images):
        shift = index % 4  # 0、1、2、3マスの移動を繰り返す
        # 高さと幅の両方向にずらす。今回の線は移動先が画像内に収まる。
        translated.append(torch.roll(image, shifts=(shift, shift), dims=(-2, -1)))
    return torch.stack(translated)


def train_and_evaluate(x_train, y_train, x_test, y_test):
    # 比較する2モデルで、初期値とミニバッチの順序をそろえる。
    torch.manual_seed(0)
    train_loader = DataLoader(
        TensorDataset(x_train, y_train), batch_size=32, shuffle=True
    )
    model = nn.Sequential(
        nn.Conv2d(1, 4, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2),
        nn.Conv2d(4, 8, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2),
        nn.Flatten(),
        nn.Linear(8 * 2 * 2, 2),
    )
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
        predictions = model(x_test).argmax(dim=1)
    return (predictions == y_test).sum().item()


def main():
    torch.manual_seed(0)
    torch.set_num_threads(1)

    clean_train, y_train = create_lines(samples_per_class=128, position=2)
    clean_test, y_test = create_lines(samples_per_class=32, position=5)

    # 2つの訓練セットは枚数もノイズも同じ。線の位置だけを変える。
    train_noise = 0.15 * torch.randn_like(clean_train)
    x_train_fixed = (clean_train + train_noise).clamp(0.0, 1.0)
    x_train_shifted = (translate_images(clean_train) + train_noise).clamp(0.0, 1.0)
    x_test = (clean_test + 0.15 * torch.randn_like(clean_test)).clamp(0.0, 1.0)

    print(f"Training images per model: {len(y_train)}")
    print(f"Test images: {len(y_test)} (line position: 5)")
    for name, images in (
        ("Fixed position (2)", x_train_fixed),
        ("Translated positions (2-5)", x_train_shifted),
    ):
        correct = train_and_evaluate(images, y_train, x_test, y_test)
        total = len(y_test)
        print(f"{name}: {correct}/{total} ({correct / total:.2%})")


if __name__ == "__main__":
    main()
