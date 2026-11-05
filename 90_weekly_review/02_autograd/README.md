# PyTorch・Digital Twin週次講座

## 第2回：自動微分（autograd）の基礎

- 学習日：2026年10月21日
- 学習時間の目安：20〜30分
- 目標：演算の記録から微分を計算し、その結果を確認する流れを理解する。

## 1. 前回のテンソル復習

```python
import torch

y = torch.arange(12)
a = y.reshape(3, 4)
b = y.reshape(-1, 2)

print(y)
print(a)
print(b)
print(a.shape)    # torch.Size([3, 4])
print(a.ndim)     # 2
print(a.numel())  # 12
```

| 操作・属性 | 意味 | 今回の例 |
| --- | --- | --- |
| `torch.arange(12)` | 0〜11の連続した整数を生成 | shapeは`[12]` |
| `reshape(3, 4)` | 要素数を保って形状を変更 | 3行4列 |
| `reshape(-1, 2)` | 列数を2にし、行数を自動計算 | 6行2列 |
| `shape` | 各次元の大きさ | `[3, 4]` |
| `ndim` | 次元数 | `2` |
| `numel()` | 全要素数 | `12` |

`reshape()`の戻り値を変数に代入して使う。`y.reshape(3, 4)`だけでは、元の`y`の形状は変更されない。

## 2. 自動微分とは

自動微分（autograd）は、実行した演算のつながりを記録し、連鎖律を使って微分を計算する仕組み。

例として、次の関数を考える。

$$
y = x^2
$$

微分すると、次の式になる。

$$
\frac{dy}{dx} = 2x
$$

したがって、$x=3$のとき、関数値と傾きは次のとおり。

$$
y = 3^2 = 9, \qquad \left.\frac{dy}{dx}\right|_{x=3} = 2 \times 3 = 6
$$

`9`は関数の値、`6`はその位置での傾き。両者を区別する。

## 3. requires_grad=Trueの意味

```python
x = torch.tensor(3.0, requires_grad=True)
y = x ** 2
```

`requires_grad=True`は、`x`について勾配を求められるよう、微分に必要な演算の記録を有効にする指定。この指定だけでは、まだ`x.grad`に微分結果は入らない。

通常の勾配計算が有効な状態では、`x`から計算した`y`も`requires_grad=True`になり、計算グラフにつながる。ここでは微分可能な浮動小数点数を使うため、`3`ではなく`3.0`と書く。

## 4. 計算グラフ

```text
順方向（関数値を計算）

[x = 3.0] ----> [二乗: y = x ** 2] ----> [y = 9.0]
   leaf               演算を記録

逆方向（y.backward()で微分）

[x.grad = 6.0] <---- [局所微分: 2x = 6] <---- [dy/dy = 1]
```

`x`は自分で作成した入力テンソルで、この例では「葉（leaf）」にあたる。順方向で演算を記録し、逆方向で出力から入力へ微分を伝える。

## 5. y.backward()とx.grad

```python
y.backward()
print(x.grad)         # tensor(6.)
print(x.grad.item())  # 6.0
```

- `y.backward()`：計算グラフを逆方向にたどって勾配を計算する。この例ではスカラーの`y`を起点に、$dy/dy=1$から始める。
- `x.grad`：葉テンソル`x`に蓄積された勾配。この例では$x=3$における$dy/dx$が入る。
- `.item()`：要素が1個のテンソルからPythonの数値を取り出す。表示に使い、取り出した数値を使う後続の計算はautogradでは追跡されない。

`backward()`は`x`の値を更新しない。重みの更新は、今後学ぶ別の手順で行う。

注意：勾配は上書きではなく蓄積される。反復学習では勾配をリセットする。また、同じ計算グラフへの単純な`backward()`の繰り返しは、通常はエラーになるため、今回の確認ではコード全体を最初から実行する。

## 6. 動作確認用コード

既存の`01_autograd_basic.py`には、基本の自動微分とNumPyの比較コードがある。以下は、自動微分部分だけを独立して確認できる最小コード。

```python
import torch

x = torch.tensor(3.0, requires_grad=True)
y = x ** 2

print("=== Forward ===")
print("x =", x.item())
print("y =", y.item())
print("x.requires_grad =", x.requires_grad)
print("y.requires_grad =", y.requires_grad)
print("x.grad before backward =", x.grad)

y.backward()

print("\n=== Backward ===")
print("x.grad =", x.grad.item())
```

期待結果：

```text
=== Forward ===
x = 3.0
y = 9.0
x.requires_grad = True
y.requires_grad = True
x.grad before backward = None

=== Backward ===
x.grad = 6.0
```

既存ファイルをPowerShellから実行する場合：

```powershell
Set-Location 'F:\010-Pytorch'
.\.venv\Scripts\Activate.ps1
python .\90_weekly_review\02_autograd\01_autograd_basic.py
```

既存ファイルには`x.grad before backward`の表示がなく、その後にNumPyの計算結果も表示される。上の期待結果は、このREADME内の最小コードに対応する。

## 7. 理解確認：x=5の場合

最小コードの`3.0`を`5.0`に変更する前に、次を予想する。

1. `y.item()`はいくつになるか。
2. `y.backward()`の後の`x.grad.item()`はいくつになるか。
3. `backward()`の前の`x.grad`は何か。
4. `backward()`によって`x`の値は変わるか。

答え：

$$
y = 5^2 = 25, \qquad \left.\frac{dy}{dx}\right|_{x=5} = 2 \times 5 = 10
$$

1. `25.0`
2. `10.0`
3. `None`（新しく作った`x`に、まだ勾配が計算されていないため）
4. 変わらない。`x.item()`は`5.0`のまま。

## 8. OpenCV・NumPyとの関係

| ライブラリ | 主な役割 | 今回の自動微分との関係 |
| --- | --- | --- |
| OpenCV | 画像・動画の読み込みや画像処理 | Pythonでは画像を通常NumPy配列として扱う |
| NumPy | 配列を使った数値計算 | 通常のNumPy演算はPyTorchの計算グラフに記録されない |
| PyTorch | テンソル演算、学習、自動微分 | 記録された対応演算を逆向きにたどって勾配を計算する |

NumPyでも二乗の値は計算できる。

```python
import numpy as np

x = np.array([1.0, 2.0, 3.0])
y = x ** 2
print(y)  # [1. 4. 9.]
```

この通常のNumPy配列には、PyTorchの`requires_grad`や`backward()`に相当する仕組みはない。

Digital Twinや画像を使う学習では、例えば次の流れを考えられる。

```text
カメラ・センサー
      |
      v
OpenCV / NumPyで取得・前処理
      |
      v
PyTorchテンソルへ変換
      |
      v
モデルで予測 --> 損失を計算 --> backward() --> パラメータ更新
```

NumPy配列からは`torch.from_numpy(array)`でテンソルを作成できる。ただし、変換前のOpenCV・NumPyの処理をさかのぼって微分できるようにはならない。画像をモデルに入れる際は、浮動小数点への変換、値のスケール、BGR/RGBの色順、HWC/CHWの軸順も確認する。

PyTorchから表示・保存用にNumPyへ渡す例は`t.detach().cpu().numpy()`。`detach()`は計算グラフから切り離すため、NumPyで処理した結果をテンソルに戻しても、元の勾配のつながりは復元されない。

補足：既存コード末尾の`x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)`はベクトル。`y = x ** 2`に対して勾配を確認するなら、今回は`y.sum().backward()`で合計をスカラーにしてから`x.grad`を見ると、`tensor([2., 4., 6.])`になる。

## 9. 今日の要点

- `reshape()`は要素数を保って形状を変更し、戻り値を使う。
- `requires_grad=True`で、勾配計算に必要な演算を記録する。
- 順方向では関数値を求め、`backward()`で逆方向に微分する。
- この例では`x.grad`に$dy/dx$が入る。
- $y=x^2$では$dy/dx=2x$。$x=3$なら値は9、傾きは6。
- 勾配計算とパラメータ更新は別の処理。
- 通常のOpenCV・NumPyの処理は、PyTorchの自動微分の対象にならない。

## 10. 次回予告（予定）

次回は「勾配を使って誤差を小さくする」をテーマに、簡単な予測式と損失関数を使う。今回求めた勾配を手がかりに、パラメータを更新する流れと、更新前に勾配をリセットする理由を学ぶ。
