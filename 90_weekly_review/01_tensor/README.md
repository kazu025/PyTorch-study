# PyTorch週次復習 第1回：テンソルの基礎

## 1. 学習テーマ

**テンソルの形状（shape）と次元数（ndim）を理解する。**

今回の目標は、テンソルの `shape`、`ndim`、`numel()` の違いを理解し、`reshape()` で形状を変更できるようになること。

## 2. テンソルとは

テンソルは、数値を複数の次元で扱うためのデータ構造。

### 1次元テンソル

$$
x = [1, 2, 3]
$$

```python
x = torch.tensor([1, 2, 3])
```

- shape：`(3,)`
- ndim：`1`
- numel：`3`

### 2次元テンソル

$$
A =
\begin{bmatrix}
1 & 2 & 3 \\
4 & 5 & 6
\end{bmatrix}
$$

```python
a = torch.tensor([[1, 2, 3],
                  [4, 5, 6]])
```

- shape：`(2, 3)`
- ndim：`2`
- numel：`6`

**重要：2行3列でも3行2列でも、軸は「行」と「列」の2つなので、ndimは2になる。**

## 3. shape・ndim・numelの違い

| 項目 | 意味 | 例 |
|---|---|---|
| `shape` | 各軸の要素数 | `(3, 4)` |
| `ndim` | 軸の数 | `2` |
| `numel()` | 全要素数 | `12` |

全要素数は各次元の大きさの積になる。

$$
\text{numel} = \prod_{i=1}^{n} \text{shape}_i
$$

例えば、

$$
(3,4) \Rightarrow 3 \times 4 = 12
$$

## 4. arange()とreshape()

### arange()

```python
y = torch.arange(12)
```

0〜11の12個の整数を生成する。

```text
tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])
```

- shape：`(12,)`
- ndim：`1`
- numel：`12`

### reshape(3, 4)

```python
a = y.reshape(3, 4)
```

3行4列に変更する。

$$
A =
\begin{bmatrix}
0 & 1 & 2 & 3 \\
4 & 5 & 6 & 7 \\
8 & 9 & 10 & 11
\end{bmatrix}
$$

- shape：`(3, 4)`
- ndim：`2`
- numel：`12`

### reshape(-1, 2)

```python
b = y.reshape(-1, 2)
```

`-1`は自動計算を意味する。

12個の要素を2列に配置するので、

$$
\text{行数} = \frac{12}{2} = 6
$$

結果は6行2列になる。

$$
B =
\begin{bmatrix}
0 & 1 \\
2 & 3 \\
4 & 5 \\
6 & 7 \\
8 & 9 \\
10 & 11
\end{bmatrix}
$$

- shape：`(6, 2)`
- ndim：`2`
- numel：`12`

**reshape()は要素数を変更せず、テンソルの形状を変更する操作。**

## 5. 実行コード

ファイル：

`90_weekly_review/01_tensor/01_tensor_shape.py`

```python
import torch

# テンソルの生成
y = torch.arange(12)

print("=== arange() / reshape() ===")
print("- y = torch.arange(12)")
print(y)
print("shape:", y.shape)
print("ndim :", y.ndim)
print("numel:", y.numel())

# 3行4列へ変形
a = y.reshape(3, 4)

print("\n- a = y.reshape(3, 4)")
print(a)
print("shape:", a.shape)
print("ndim :", a.ndim)
print("numel:", a.numel())

# 列数を2にして行数を自動計算
b = y.reshape(-1, 2)

print("\n- b = y.reshape(-1, 2)")
print(b)
print("shape:", b.shape)
print("ndim :", b.ndim)
print("numel:", b.numel())
```

## 6. 実行結果

```text
=== arange() / reshape() ===
- y = torch.arange(12)
tensor([ 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11])
shape: torch.Size([12])
ndim : 1
numel: 12

- a = y.reshape(3, 4)
tensor([[ 0,  1,  2,  3],
        [ 4,  5,  6,  7],
        [ 8,  9, 10, 11]])
shape: torch.Size([3, 4])
ndim : 2
numel: 12

- b = y.reshape(-1, 2)
tensor([[ 0,  1],
        [ 2,  3],
        [ 4,  5],
        [ 6,  7],
        [ 8,  9],
        [10, 11]])
shape: torch.Size([6, 2])
ndim : 2
numel: 12
```

## 7. OpenCVとの関係

OpenCVで読み込むカラー画像のNumPy配列は、一般的に次の形状になる。

```text
(高さ, 幅, チャンネル数)
```

例えば640×480のカラー画像なら、

```text
(480, 640, 3)
```

となる。

一方、PyTorchで画像をニューラルネットワークに入力する際には、一般的に、

```text
(バッチ数, チャンネル数, 高さ, 幅)
```

という形状を使用する。

1枚の画像なら、

```text
(1, 3, 480, 640)
```

となる。

この違いを理解することが、OpenCVとPyTorchを組み合わせた画像認識処理につながる。

※軸の並べ替えには `permute()` などを使用する。`reshape()`だけでは、一般的にチャンネルの並び替えを正しく実現できない。

## 8. 理解確認

**問題**

```python
x = torch.arange(12)

a = x.reshape(3, 4)
b = x.reshape(-1, 2)
```

それぞれのshapeを求める。

**回答**

```text
a.shape = (3, 4)  # 3行4列
b.shape = (6, 2)  # 6行2列
```

両方ともndimは2、numelは12。

**結果：正解。実際にPythonで動作確認できた。**

## 9. 今回のトラブルと原因

最初の実行では、`a`と`b`に以前の6要素のテンソルの結果が表示されていた。

原因は、意図した `reshape()` 処理を実行していなかったこと。

修正後は、

```text
y.numel() = 12
a.numel() = 12
b.numel() = 12
```

となり、正しく動作することを確認した。

**学んだこと：実行結果のshapeとnumelを確認すれば、意図したデータ構造になっているか検証できる。**

## 10. 結論メモ

### 成果

- テンソルの次元数と形状の違いを理解した。
- `torch.arange()`の動作を確認した。
- `reshape()`による形状変更を実行した。
- `reshape(-1, 2)`の自動計算を理解した。
- 要素数が維持されることを実行結果から確認した。

### 今後の注意点

- `shape`は軸ごとの要素数、`ndim`は軸の数。
- `reshape()`の前後で全要素数は変わらない。
- 1次元の`(3,)`と2次元の`(3, 1)`は異なる。
- `reshape(-1, 1)`は線形回帰やニューラルネットワークの入力形状を整える際にも使用する。

### 次回テーマ

**自動微分（autograd）の復習**

特に以下を理解する。

- `requires_grad=True`の意味
- `backward()`の役割
- なぜ`a.grad`に微分結果が格納されるのか

まずは今回のshapeとreshapeを短時間で復習してから、次のテーマに進む。