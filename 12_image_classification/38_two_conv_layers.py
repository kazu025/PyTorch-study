"""38_two_conv_layers.py

2段の畳み込みを使って、8×8の縦線・横線を分類する。
各層を通るときのTensorの形を確認する。
"""

from importlib import import_module

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# 36番と同じ方法で画像と正解ラベルを作る。
create_dataset = import_module("36_simple_cnn").create_dataset


def main():
    torch.manual_seed(0)
    torch.set_num_threads(1)

    x_train, y_train = create_dataset(samples_per_class=128)
    x_test, y_test = create_dataset(samples_per_class=32)
    train_loader = DataLoader(
        TensorDataset(x_train, y_train), batch_size=32, shuffle=True
    )

    model = nn.Sequential(
        nn.Conv2d(in_channels=1, out_channels=4, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2),
        # 1段目が作った4チャンネルを受け取り、8チャンネルを作る。
        nn.Conv2d(in_channels=4, out_channels=8, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2),
        nn.Flatten(),
        nn.Linear(8 * 2 * 2, 2),
    )

    # 画像1枚を使い、各層の出力をそのまま次の層へ渡す。
    print("=== Tensor shapes ===")
    with torch.no_grad():
        features = x_test[:1]
        print(f"Input        : {tuple(features.shape)}")
        for number, layer in enumerate(model, start=1):
            features = layer(features)
            print(f"{number}. {type(layer).__name__:12s}: {tuple(features.shape)}")

    # Conv2dの重みの形は (出力チャンネル, 入力チャンネル, 高さ, 幅)。
    second_conv = model[3]
    print(f"Second Conv2d weights: {tuple(second_conv.weight.shape)}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    model.train()
    for epoch in range(1, 13):
        loss_sum = 0.0
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(batch_x)

        if epoch in (1, 4, 8, 12):
            average_loss = loss_sum / len(x_train)
            print(f"Epoch {epoch:2d}: train loss = {average_loss:.4f}")

    model.eval()
    with torch.no_grad():
        predictions = model(x_test).argmax(dim=1)
        correct_count = (predictions == y_test).sum().item()

    print(f"Test accuracy: {correct_count}/{len(y_test)} ({correct_count / len(y_test):.2%})")


if __name__ == "__main__":
    main()
