# 01 Tensor Basic

PyTorchの基本データ構造であるTensorの生成、基本操作、行列演算、形状変換を学習するサンプルプログラムです。

## 学習内容

### 01_create_tensor.py — Tensorの基本

Tensorの生成と基本的な操作を確認します。

- `torch.tensor()`：Tensorの生成
- `shape`：Tensorの形状
- `dtype`：要素のデータ型
- `ndim`：次元数
- `device`：Tensorが配置されているデバイス
- インデックスによる要素へのアクセス
- スライスによる行・列の取り出し
- スカラーとの加算・乗算
- `sum()`、`mean()`：合計・平均
- `torch.rand()`：乱数Tensorの生成

使用するTensor：

```python
x = torch.tensor([
    [1.0, 2.0, 3.0],
    [4.0, 5.0, 6.0]
])
```

形状は `(2, 3)` で、2行3列のTensorです。

### 02_tensor_operation.py — Tensorの演算と形状変換

2次元Tensorを使った演算と、形状の変更を確認します。

- `a + b`：要素ごとの加算
- `a * b`：要素ごとの乗算
- `a @ b`：行列積
- `torch.matmul(a, b)`：行列積
- `reshape()`：Tensorの形状変更
- `.T`：2次元Tensorの転置

**要素ごとの積と行列積の違い**

```python
a * b   # 同じ位置の要素を掛ける
a @ b   # 行列積を計算する
```

**reshapeの例**

6個の要素を持つ1次元Tensorを、2行3列または3行2列のTensorに変換します。

```python
x = torch.tensor([1., 2., 3., 4., 5., 6.])

y = x.reshape(2, 3)
z = x.reshape(3, 2)
```

**転置の例**

```python
y.T
```

2行3列のTensorを転置すると、3行2列になります。

## 実行方法

プロジェクトルートで仮想環境を有効にした後、以下を実行します。

```powershell
python .\01_tensor_basic\01_create_tensor.py
python .\01_tensor_basic\02_tensor_operation.py
```

## 学習のポイント

1. TensorはPyTorchの基本的なデータ構造である。
2. `shape` で各次元のサイズを確認できる。
3. 要素ごとの乗算と行列積は異なる演算である。
4. `reshape()` は要素数を変えずに形状を変更する。
5. 転置によって行と列を入れ替えられる。

これらの基本操作は、今後の自動微分やニューラルネットワークの入力データ処理にも使用します。

## 次の学習

`02_autograd` — PyTorchによる自動微分と偏微分