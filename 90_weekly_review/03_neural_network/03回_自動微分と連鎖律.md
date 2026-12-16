# PyTorch・Digital Twin週次講座

## 第3回：自動微分と連鎖律（Chain Rule）

- 学習日：2026年10月28日
- 学習時間の目安：20〜30分
- 目標：複数の演算を組み合わせた関数について、連鎖律による手計算とPyTorchの自動微分の結果を確認する。

前回のREADMEでは、次回を「勾配を使って誤差を小さくする」と予告していた。実際の第3回では、その前段階として連鎖律を学習した。勾配の計算とパラメータ更新は別の処理として整理する。

今回分は`90_weekly_review/02_autograd/03_chain_rule/README.md`として保存する。前回の`02_autograd/README.md`はそのまま残し、上書きしない。実行コードも今回のフォルダーにまとめる。

## 1. 前回の自動微分復習

```python
import torch

x = torch.tensor(3.0, requires_grad=True)
y = x ** 2
y.backward()

print(y.item())       # 9.0
print(x.grad.item())  # 6.0
```

$$
y=x^2, \qquad \frac{dy}{dx}=2x
$$

したがって、$x=3$では関数値は9、傾きは6になる。

| 操作・属性 | 意味 | 今回の復習例 |
| --- | --- | --- |
| `requires_grad=True` | 勾配計算に必要な演算の記録を有効にする | 入力`x`に指定 |
| `y = x ** 2` | 順方向の計算 | `y = 9.0` |
| `y.backward()` | 逆方向に勾配を計算する | $dy/dx=6$ |
| `x.grad` | 葉テンソル`x`に蓄積された勾配 | `tensor(6.)` |

`backward()`は微分計算を開始する命令で、`x.grad`は計算結果を確認する場所。`backward()`だけでは`x`の値は変わらない。

## 2. 複数の演算を組み合わせる

今回は次の関数を考える。

$$
y=(2x+1)^2
$$

途中の計算を$u$と置くと、2段階に分けられる。

$$
u=2x+1, \qquad y=u^2
$$

$x=3$のとき、順方向の計算は次のとおり。

$$
u=2\times3+1=7, \qquad y=7^2=49
$$

`49`は関数の値。これから求める$dy/dx$は、入力$x$に対する出力$y$の傾きなので、両者を区別する。

## 3. 連鎖律とは

連鎖律（Chain Rule）は、合成した関数の微分を、途中の演算の微分を掛け合わせて求める規則。

$$
y=f(u), \qquad u=g(x)
$$

の場合、次の式を使う。

$$
\boxed{\frac{dy}{dx}=\frac{dy}{du}\cdot\frac{du}{dx}}
$$

今回の例では、まず$y$を$u$について微分する。

$$
y=u^2 \quad\Rightarrow\quad \frac{dy}{du}=2u=2\times7=14
$$

次に、$u$を$x$について微分する。

$$
u=2x+1 \quad\Rightarrow\quad \frac{du}{dx}=2
$$

2つの微分を掛け合わせる。

$$
\frac{dy}{dx}=14\times2=\boxed{28}
$$

一般の$x$では、$dy/dx=2(2x+1)\times2=4(2x+1)$になる。

## 4. 計算グラフ

```text
順方向（関数値を計算）

[x = 3.0] --[u = 2x + 1]--> [u = 7.0] --[y = u²]--> [y = 49.0]
   leaf                      non-leaf

逆方向（y.backward()で微分）

[dy/dx = 28] <--[× du/dx = 2]-- [dy/du = 14] <--[× 2u = 14]-- [dy/dy = 1]
```

スカラーの`y`から$dy/dy=1$を起点に、局所的な微分を掛けながら入力へ戻る。途中の$14$に、さらに$du/dx=2$を掛けることで、`x.grad`は28になる。

この逆方向の計算が、ニューラルネットワークの誤差逆伝播法（Backpropagation）の基礎になる。

## 5. y.backward()・x.gradと中間u.grad

```python
x = torch.tensor(3.0, requires_grad=True)
u = 2 * x + 1
y = u ** 2

print(x.grad)  # None
y.backward()
print(x.grad)  # tensor(28.)
```

- `x`：自分で作った葉（leaf）テンソル。`y.backward()`の後、`x.grad`に$dy/dx=28$が蓄積される。
- `u`：演算から作られた非葉（non-leaf）テンソル。通常、`u.grad`には勾配を保持しない。
- `y.backward()`：演算を逆にたどって微分する。今回の`y`はスカラーなので引数は不要。

`u`の勾配も逆方向の計算に使われている。ただし、**計算に使うことと、`.grad`に保持することは別**。通常の`u.grad`を参照すると`None`となり、警告が出る場合がある。

中間の勾配も確認したい場合は、新しく計算グラフを作り、`backward()`より前に`u.retain_grad()`を呼ぶ。

```python
import torch

x = torch.tensor(3.0, requires_grad=True)
u = 2 * x + 1
u.retain_grad()
y = u ** 2
y.backward()

print(u.grad.item())  # 14.0（dy/du）
print(x.grad.item())  # 28.0（dy/dx）
```

`retain_grad()`は中間の勾配を保持する指定。入力まで微分するために必須ではない。

注意：勾配は上書きではなく蓄積される。反復学習ではリセットが必要。また、同じ計算グラフに単純に`backward()`を繰り返すと通常はエラーになるため、今回の確認ではコード全体を最初から実行する。

## 6. 動作確認用コード

ファイル：`90_weekly_review/02_autograd/03_chain_rule/02_chain_rule.py`

授業で示された`02_autograd/02_chain_rule.py`を、今回分のREADMEと同じフォルダーにまとめた配置。

```python
import torch

# 微分を追跡する入力テンソル
x = torch.tensor(3.0, requires_grad=True)

# 順方向の計算
u = 2 * x + 1
y = u ** 2

print("=== Forward ===")
print("x =", x.item())
print("u =", u.item())
print("y =", y.item())
print("x.grad before backward =", x.grad)

# 逆方向の微分計算
y.backward()

print("\n=== Backward ===")
print("x.grad =", x.grad.item())

# 数式による確認
expected = 4 * (2 * x.item() + 1)
print("expected =", expected)
```

期待結果：

```text
=== Forward ===
x = 3.0
u = 7.0
y = 49.0
x.grad before backward = None

=== Backward ===
x.grad = 28.0
expected = 28.0
```

プロジェクトに配置した後、PowerShellから実行する場合：

```powershell
Set-Location 'F:\010-Pytorch'
.\.venv\Scripts\Activate.ps1
python .\90_weekly_review\02_autograd\03_chain_rule\02_chain_rule.py
```

`.item()`は1要素のテンソルからPythonの数値を取り出す。この例では表示と手計算の照合に使っている。微分する式`u`と`y`は、テンソルのまま計算する。

## 7. 理解確認：x=2、u=3x+2の場合

```python
import torch

x = torch.tensor(2.0, requires_grad=True)
u = 3 * x + 2
y = u ** 2
y.backward()

print(x.grad)
```

実行する前に、次を予想する。

1. `u.item()`と`y.item()`はいくつになるか。
2. $dy/du$と$du/dx$はいくつになるか。
3. `x.grad`には何が表示されるか。
4. `backward()`によって`x`の値は変わるか。

答え：

$$
u=3\times2+2=8, \qquad y=8^2=64
$$

$$
\frac{dy}{du}=2u=16, \qquad \frac{du}{dx}=3
$$

$$
\frac{dy}{dx}=16\times3=48
$$

1. `8.0`と`64.0`
2. `16`と`3`
3. `tensor(48.)`（`x.grad.item()`なら`48.0`）
4. 変わらない。`x.item()`は`2.0`のまま。

## 8. OpenCV・NumPyとの関係

| ライブラリ | 主な役割 | 今回の連鎖律との関係 |
| --- | --- | --- |
| OpenCV | 画像・動画の取得や画像処理 | 通常の画像処理はPyTorchの計算グラフに記録されない |
| NumPy | 配列を使った数値計算 | 関数値は計算できるが、通常の配列は自動微分の演算履歴を保持しない |
| PyTorch | テンソル演算、学習、自動微分 | 記録した対応演算に連鎖律を適用し、勾配を求める |

```python
import numpy as np

x = np.array(3.0)
u = 2 * x + 1
y = u ** 2
print(y)  # 49.0
```

NumPyでも$y=49$は求められるが、この計算にPyTorchの`backward()`を適用することはできない。

Digital Twinや画像認識では、例えば次の流れになる。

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
                                  連鎖律
```

`torch.from_numpy(array)`で変換しても、変換前のOpenCV・NumPyの処理をさかのぼって微分できるようにはならない。画像入力では、浮動小数点への変換、値のスケール、BGR/RGBの色順、HWC/CHWの軸順も確認する。

表示・保存のために`t.detach().cpu().numpy()`でNumPyへ渡すと、`detach()`で計算グラフから切り離される。NumPyで処理した結果をテンソルに戻しても、元の勾配のつながりは復元されない。

ニューラルネットワークでも、例えば$z=wx+b$、$a=f(z)$、$L=\mathrm{Loss}(a,t)$というスカラーの計算なら、次の連鎖律で重みの勾配を求める。

$$
\frac{\partial L}{\partial w}
=\frac{\partial L}{\partial a}
\cdot\frac{\partial a}{\partial z}
\cdot\frac{\partial z}{\partial w}
$$

$w$は重み、$b$はバイアス、$f$は活性化関数、$t$は正解値。今回の考え方が、損失から重みへ勾配を伝える計算につながる。

## 9. 今日の要点

- $y=(2x+1)^2$は、$u=2x+1$と$y=u^2$に分けて考える。
- $x=3$では$u=7$、$y=49$になる。
- 連鎖律は$dy/dx=(dy/du)(du/dx)$。
- 今回は$dy/du=14$、$du/dx=2$なので、$dy/dx=28$。
- `backward()`は計算グラフを逆にたどり、連鎖律に基づいて勾配を求める。
- 葉テンソル`x`の`x.grad`には28が蓄積される。
- 非葉テンソル`u`の勾配を保持するには、事前に`u.retain_grad()`を呼ぶ。
- 勾配の計算とパラメータ更新は別の処理。
- 通常のOpenCV・NumPyの処理は、PyTorchの自動微分の対象にならない。

## 10. 次回予告（予定）

第3回の授業で示された次回テーマは、**「ニューラルネットワークの最小構成 ― 1つのニューロン」**。

$$
y=wx+b
$$

入力・重み・バイアス・出力の関係を確認し、`nn.Linear`による表現につなげる。まずは1つのニューロンの計算を理解する。

前回READMEで予告していた「勾配によるパラメータ更新」は、今回の実施内容には含めない。今回学んだ連鎖律を土台に、今後、損失を小さくする更新処理と勾配のリセットを学ぶ。
