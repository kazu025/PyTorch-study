'''
ニューラルネットワークの重み(weights)とバイアス(bias)の役割を理解する。
'''
import torch
import torch.nn as nn

# 1入力1出力のモデル
# 入力特徴量が１個、出力特徴量が１個の線形モデルを定義
model = nn.Linear(1, 1)

# 重みとバイアスの初期値を確認
# この時点では、重みとバイアスはランダムに初期化されている
print("初期の重み:", model.weight.item())
print("初期のバイアス:", model.bias.item())

# 重みとバイアスを手動で設定する
with torch.no_grad(): # このブロック内では勾配計算を行わない
    model.weight.fill_(2.0)  # 重みを2に設定
    model.bias.fill_(1.0)    # バイアスを1に設定

print("更新後の重み:", model.weight.item())
print("更新後のバイアス:", model.bias.item())

# 入力テンソル
x = torch.tensor([[3.0]])  # 入力値3.0

# forward計算
# 内部で y = x * weight + bias が計算される
y = model(x)
print("入力:", x.item())
print("出力:", y.item())

print("=== shape ===")
print("入力の shape:", x.shape)
print("出力の shape:", y.shape)

print("=== model のパラメータ ===")
for name, param in model.named_parameters():
    print(f"{name}: {param.item()}")  

print("=== model の状態辞書 ===")
for name, param in model.state_dict().items():
    print(f"{name}: {param.item()}")

print("=== model の構造 ===")
print(model)


