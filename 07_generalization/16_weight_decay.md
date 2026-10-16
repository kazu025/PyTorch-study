Weight Decayは、モデルの重みが必要以上に大きくならないように抑える仕組みです。過学習を防ぐための正則化の一つです。

通常の学習では、予測誤差であるMSEを小さくします。

$$ L_{\mathrm{MSE}} = \frac{1}{N}\sum(\hat{y}-y)^2 $$

Weight Decayを使うと、概念的には重みの大きさに対するペナルティも加えます。

$$ L_{\mathrm{total}} = L_{\mathrm{MSE}} + \frac{\lambda}{2}\sum_i \theta_i^2 $$

-   $\theta_i$：モデルの重みやバイアス
-   $\lambda$：Weight Decayの強さ
-   今回は `0.01`

コードでは次の部分です。

```
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01,
    weight_decay=0.01,
)
```

重みが大きくなるほどペナルティも大きくなるため、オプティマイザは「予測誤差を小さくしつつ、パラメータもなるべく小さくする」ように更新します。

イメージとしては、各パラメータがゴムでゼロ方向に引っ張られている状態です。

```
予測誤差による更新
        ↓
重みを最適な方向へ動かす

Weight Decay
        ↓
重みが大きくなりすぎないようゼロ方向へ引く
```

今回の結果は、その効果をよく表しています。

|条件|Train Loss|Validation Loss|
|--|--|--|
|Weight Decayなし|0.000000|0.132165|
|Weight Decayあり|0.071508|0.076548|

Weight Decayなしでは、学習データをほぼ完全に記憶しています。その結果、ノイズまで覚えてしまい、検証データの誤差が大きくなりました。

Weight Decayありでは、学習データを完全には記憶していないためTrain Lossは残ります。一方で、滑らかで単純な関係を学びやすくなり、Validation Lossは小さくなりました。

なお、`16_weight_decay.py` が表示する `train_loss` はMSEだけです。Weight Decayのペナルティは `optimizer.step()` の内部でパラメータ更新に反映されるため、表示されるMSEには直接加算されていません。

Early Stoppingとの違いは、対策する場所です。

-   Early Stopping：学習を続ける時間を制限する
-   Weight Decay：毎回のパラメータ更新を制限する

この2つは同時に使うこともできます。