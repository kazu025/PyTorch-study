"""40_compare_cnn_depth.py

同じ縦線・横線の画像で、畳み込みが1層のCNNと2層のCNNを比較する。
"""

from importlib import import_module

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

create_dataset = import_module("36_simple_cnn").create_dataset


def train_and_evaluate(model, train_dataset, x_test, y_test):
    # モデルの初期化とは別の乱数生成器で、画像の取り出し順をそろえる。
    shuffle_generator = torch.Generator().manual_seed(0)
    train_loader = DataLoader(
        train_dataset, batch_size=32, shuffle=True, generator=shuffle_generator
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
    x_train, y_train = create_dataset(samples_per_class=128)
    x_test, y_test = create_dataset(samples_per_class=32)
    train_dataset = TensorDataset(x_train, y_train)

    # 36番の構成。4枚の4×4特徴マップを分類層へ渡す。
    torch.manual_seed(1)
    one_conv = nn.Sequential(
        nn.Conv2d(1, 4, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(4 * 4 * 4, 2),
    )

    # 38・39番の構成。1段目の初期値を同じにして比較する。
    torch.manual_seed(1)
    two_convs = nn.Sequential(
        nn.Conv2d(1, 4, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(4, 8, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(8 * 2 * 2, 2),
    )

    print(f"Train images: {len(y_train)}")
    print(f"Test images : {len(y_test)}")
    for name, model in (("1 Conv2d", one_conv), ("2 Conv2d", two_convs)):
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        correct = train_and_evaluate(model, train_dataset, x_test, y_test)
        total = len(y_test)
        print(f"{name}: {parameter_count} parameters, {correct}/{total} ({correct / total:.2%})")


if __name__ == "__main__":
    main()
