"""36_simple_cnn.py

8×8の画像に描いた線を、縦線（0）と横線（1）に分類する。
35番と同じ層を使い、畳み込みフィルタの学習前後を比べる。
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# 8x8の白黒画像`samples_per_class*2`枚作成し、ノイズを載せる。
def create_dataset(samples_per_class):
    """位置を変えた縦線・横線の画像と正解ラベルを作る。"""
    images = torch.zeros(samples_per_class * 2, 1, 8, 8)
    labels = torch.zeros(samples_per_class * 2, dtype=torch.long)
    labels[samples_per_class:] = 1
    positions = torch.randint(1, 7, (samples_per_class * 2,))

    for index, position in enumerate(positions.tolist()):
        if labels[index].item() == 0:
            images[index, 0, :, position] = 1.0  # 縦線は1列を白くする
        else:
            images[index, 0, position, :] = 1.0  # 横線は1行を白くする

    # 画像の各ピクセルにランダムな明るさのノイズを加え、その値を0.0~1.0に収める処理
    images = (images + 0.15 * torch.randn_like(images)).clamp(0.0, 1.0)
    return images, labels


def main():
    torch.manual_seed(0)
    torch.set_num_threads(1)

    # 訓練用とテスト用の画像を別々に生成する。
    x_train, y_train = create_dataset(samples_per_class=128)
    x_test, y_test = create_dataset(samples_per_class=32)
    train_loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=32,
        shuffle=True,
    )

    # Nはミニバッチ内の画像枚数。
    model = nn.Sequential(
        nn.Conv2d(1, 4, kernel_size=3, padding=1),  # (N, 4, 8, 8)
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2),      # (N, 4, 4, 4)
        nn.Flatten(),                              # (N, 64)
        nn.Linear(4 * 4 * 4, 2),                    # (N, 2)
    )

    # detachで勾配の記録から切り離し、cloneで現在の値を保存する。
    initial_kernel = model[0].weight[0, 0].detach().clone()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    print(f"Train images: {x_train.shape}")
    print(f"Test images : {x_test.shape}")
    print("\n=== Training ===")

    epochs = 12
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0

        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(batch_x)

        average_loss = loss_sum / len(x_train)
        if epoch in (1, 4, 8, epochs):
            print(f"Epoch {epoch:2d}: train loss = {average_loss:.4f}")

    model.eval()
    with torch.no_grad():
        test_logits = model(x_test)
        predictions = test_logits.argmax(dim=1)
        accuracy = (predictions == y_test).float().mean().item()

    print("\n=== Test ===")
    print(f"Logits shape : {test_logits.shape}")
    print(f"Test accuracy: {accuracy:.2%}")
    print(f"Labels      : {y_test[[0, 1, 2, 32, 33, 34]].tolist()}")
    print(f"Predictions : {predictions[[0, 1, 2, 32, 33, 34]].tolist()}")

    trained_kernel = model[0].weight[0, 0].detach()
    print("\n=== First 3 x 3 kernel ===")
    print("Before training:")
    print(initial_kernel)
    print("After training:")
    print(trained_kernel)
    print(f"Maximum absolute change: {(trained_kernel - initial_kernel).abs().max().item():.4f}")


if __name__ == "__main__":
    main()
