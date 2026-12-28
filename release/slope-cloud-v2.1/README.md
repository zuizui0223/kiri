# kiri slope cloud V2.1
**Low-cloud frequency on the mountain slopes of Japan: by day through the year, at night from May to October (500 m, 250 m and 100 m)**
日本の山の斜面に低い雲がかかる頻度（昼は一年を通して、夜は5〜10月。500 m・250 m・100 m）

> **This is not a fog dataset.** It does not tell whether a cloud touches the ground.
> **霧のデータではありません。** 雲が地面に触れているかは区別していません。

## 日本語
昼の地図は、ひまわり8号（2020年8月〜2022年11月）と9号（2023年8月〜2026年11月）の画像（毎日4回、日本時間 8:00、10:30、12:00、15:00）から、低い雲が見えた割合を求めました。5〜10月の層は、韓国の衛星GK2Aと合わせて精度を上げています。細かい地図（100 mと250 m）には、NASAの衛星TerraとAquaの250 m画像も使いました。標高の影響を除いた「同じ標高での差」も付けたので、生物の分布と雲の関係を、標高と分けて調べられます。夜（午前1時半ごろ、5〜10月）の地図は、3機の衛星の赤外画像（375 m）から作りました。**V2.0から、冬半年（11〜4月）の昼の地図も入りました。**

| ファイル | 格子 | 中身 |
|---|---|---|
| `kiri_slope_cloud_500m.tif` | 0.005° | 頻度16層（下の表） |
| `kiri_slope_cloud_500m_equal_elevation_difference.tif` | 0.005° | 5〜10月の頻度（`warm`）− まわりの同じ標高の平均（標高200 m以上） |
| `kiri_slope_cloud_500m_total_estimate.tif` | 0.005° | **低い雲の総量の推定**（5〜10月の昼）。1層目が総量、2層目がそのうち「上空の雲の下にある」と推定した分 |
| `kiri_slope_cloud_500m_total_by_month.tif` | 0.005° | **月ごとの総量の推定**（5月〜10月の6層：`total_may`〜`total_oct`） |
| `kiri_slope_cloud_500m_total_morning_afternoon.tif` | 0.005° | **朝（9時、`total_0900`）と昼すぎ（15時、`total_1500`）の総量の推定**（5〜10月）。2つの平均は `total_estimate` の1層目と一致します |
| `kiri_slope_cloud_500m_nov_apr_day.tif` | 0.005° | **冬半年（11〜4月）の昼の低い雲**：`day_low_nov_apr` 見えた割合、`day_high_nov_apr` 上空の雲で隠れた割合、`day_total_nov_apr` **総量の推定**。雪の多い所は値なし |
| `kiri_slope_cloud_500m_nov_apr_day_by_month.tif` | 0.005° | 冬半年の昼の総量の**月ごとの推定**（11月〜4月の6層：`day_total_nov`〜`day_total_apr`） |
| `kiri_slope_cloud_500m_nov_apr_equal_elevation_difference.tif` | 0.005° | `day_low_nov_apr` − まわりの同じ標高の平均（標高200 m以上） |
| `kiri_slope_cloud_500m_nov_apr_quality.tif` | 0.005° | 1 検証（1 合格、2 未検証、3 不合格、0 値なし・標高200 m未満）、2 雪の印の割合（最も多い月、%。255は観測不足か海）、3 観測回数÷20 |
| `kiri_slope_cloud_500m_night.tif` | 0.005° | **夜（午前1時半ごろ）の低い雲**（5〜10月）：`night_low` 見えた割合、`night_high` 上空の雲で隠れた割合、`night_total` **総量の推定** |
| `kiri_slope_cloud_500m_night_by_month.tif` | 0.005° | 夜の総量の**月ごとの推定**（`night_total_may`〜`night_total_oct`） |
| `kiri_slope_cloud_500m_night_equal_elevation_difference.tif` | 0.005° | `night_low` − まわりの同じ標高の平均（標高200 m以上） |
| `kiri_slope_cloud_500m_night_quality.tif` | 0.005° | 1 検証（1 合格、2 未検証、3 不合格、0 標高200 m未満）、2 観測回数÷10 |
| `kiri_slope_cloud_500m_quality.tif` | 0.005° | 1 検証（1 合格、2 未検証、3 不合格、0 標高200 m未満）、2 雪または欠測の月数、3 5〜10月の観測数÷20、4 標高÷20 |
| `kiri_slope_cloud_hourly_500m.tif` | 0.005° | 8〜15時の1時間ごとの頻度8層（5〜10月）、昼すぎ−朝の差、その「同じ標高での差」（下の説明） |
| `kiri_slope_cloud_hourly_500m_quality.tif` | 0.005° | 1 検証（1 合格、2 未検証、3 不合格、0 標高200 m未満）、2 最も少ない時刻の観測数÷5 |
| `kiri_slope_cloud_100m.tif` | 0.001° | 朝10:30の頻度（5〜10月） |
| `kiri_slope_cloud_100m_equal_elevation_difference.tif` | 0.001° | 上の頻度 − まわりの同じ標高の平均（標高200 m以上） |
| `kiri_slope_cloud_100m_quality.tif` | 0.001° | 1 森林（MODISを使った、検証した方法）、2 ほかの土地（森林と混ざる500 m画素でだけ検証。下の「細かい地図の読み方」）、3 森林（MODISの値がなく、V1.3.2と同じ方法）、0 値なし |
| `kiri_slope_cloud_100m_kyushu_nov_apr.tif` | 0.001° | **九州と周辺の島の冬半年（11〜4月）の昼、100 m**：`day_low_1030_nov_apr` 朝10:30に見えた割合、`day_low_nov_apr` 昼の平均で見えた割合、`day_total_nov_apr` **総量の推定**。V2.1で新しく追加（北緯27〜35度・東経128.5〜132.5度） |
| `kiri_slope_cloud_100m_kyushu_nov_apr_equal_elevation_difference.tif` | 0.001° | 上の `day_low_nov_apr` − まわりの同じ標高の平均（標高200 m以上） |
| `kiri_slope_cloud_100m_kyushu_nov_apr_quality.tif` | 0.001° | 1 森林（検証した方法）、2 ほかの土地（未検証）、3 森林（標高100 m以下など。地形と500 m版だけの推定）、4 500 m版の値をそのまま入れた所（小さな島や岬）、0 値なし |
| `kiri_slope_cloud_100m_kyushu_may_oct.tif` | 0.001° | **九州と周辺の島の5〜10月の昼、100 m**：`day_low_may_oct` 昼の平均で見えた割合、`day_total_may_oct` **総量の推定**。V2.1で新しく追加 |
| `kiri_slope_cloud_100m_kyushu_may_oct_equal_elevation_difference.tif` | 0.001° | 上の `day_low_may_oct` − まわりの同じ標高の平均（標高200 m以上） |
| `kiri_slope_cloud_100m_kyushu_may_oct_quality.tif` | 0.001° | 1〜3は `kiri_slope_cloud_100m_quality.tif` と同じ分け方、4 500 m版の値をそのまま入れた所、0 値なし |
| `kiri_slope_cloud_250m_early_afternoon.tif` | 0.0025° | **昼すぎ（13時ごろ）の頻度**（5〜10月） |
| `kiri_slope_cloud_250m_early_afternoon_equal_elevation_difference.tif` | 0.0025° | 上の頻度 − まわりの同じ標高の平均（標高200 m以上） |
| `kiri_slope_cloud_250m_early_afternoon_quality.tif` | 0.0025° | 100 m版の品質と同じ分け方 |

頻度と差は整数です。**0.0001を掛けると割合（0〜1）** になります（Rのterraは自動で掛けます）。座標はEPSG:4326です。

| 500 m版の層 | 意味 |
|---|---|
| warm | 5〜10月（**主な層**）★ |
| annual、MAM、JJA、SON、DJF | 年、季節（冬と春は雪のため参考値。annualとDJFは山の26%で欠測）。**冬は、上の `nov_apr` の4ファイルを使ってください** |
| warm_0800、1030、1200、1500 | 5〜10月の時刻別 ★ |
| wind_N、E、S、W | 5〜10月の風向き別（風が吹いてくる向き、850 hPa、3 m/s以上） |
| warm_high | 上空の雲で隠れた割合 |
| warm_corrected | 5〜10月。上空の雲で隠れた時刻を除いて数えた頻度 ★ |

★ ひまわりとGK2Aの2機を合わせた値。ほかの層はひまわりだけです。

**V2.0からの変更：九州の昼の雲を、夏も冬も100 mにしました**
- **九州と周辺の島**（北緯27〜35度・東経128.5〜132.5度）の、昼の平均で見えた割合と総量の推定を、5〜10月と11〜4月で、同じ100 mの格子にそろえました。それぞれに「同じ標高での差」と品質が付きます。
- **冬**：500 m版の冬の地図は、2.5 kmより粗い模様ならLandsatとよく合います（九州15山域、雑音を補正した相関0.90）。しかし、それより細かい差は、夏の地図を使うのと変わりませんでした（0.67と0.68）。そこで、地形と、冬のSentinel-2とMODIS（2001〜2019年）の画像から細かい差を推定しました。学習に使っていない6山域のLandsatで、周囲約2.5 kmとの差の相関が0.62から0.87に上がりました（どちらも雑音を補正）。別の衛星・別の時刻（VIIRS、13時半ごろ）でも、九州15山域のすべてで500 m版より良くなりました。
- **夏**：公開中の朝10:30の100 m版と昼すぎの250 m版を合わせて、昼の平均の細かい差にしました。九州7山域で、Landsat（10:30）とVIIRS（13:30）の平均との相関は0.66で、500 m版（0.60）、10:30の100 m版（0.64）、昼すぎの250 m版（0.64）のどれよりも高くなりました。
- **冬の雲は、冬の乾きの目印になります。** 標高400 m以上の湿度計32地点で、冬の飽差（空気の乾き）を予測すると、冬の総量を足した時だけ誤差が約4割小さくなり、夏の総量では変わりませんでした（下の「精度」）。
- V2.0までのファイルは、すべてV2.0と同じです。`kiri_points.R` と `kiri_points.py` は、これらの層も読み取ります（列名の終わりが `_100m`）。

**九州の100 m版の読み方**
- **雲の量の正しさは500 m版と同じです**（冬を500 mに平均すると、500 m版との差の標準偏差は0.26ポイント）。良くなるのは、近くの画素どうしの順番です。周囲約2.5 kmとの差の標準偏差は約0.4ポイントで、差そのものは小さめです。
- 夏と冬の総量（`day_total_may_oct` と `day_total_nov_apr`）は引き算できます。`day_low_` の2つは、時刻と作り方が違うので、引き算しないでください。
- 確かめたのは森林（品質1）です。冬は、正解のLandsatの雲の数え方を変えると（米国地質調査所の雲の印CFMask）、公開中の夏の100 m版（10:30）との差は小さく、取り置きの九州4山域ではほぼ同じでした。VIIRSでは、同じ4山域でも冬の100 m版のほうが良くなりました（0.54と0.47）。
- 冬の細かい差は、朝10:30の衛星で学習しました。昼の平均と総量の層は、その差に0.91を掛けて作りました。九州では、10:30の細かい模様が12:00・15:00と、雑音を補正した相関で0.97・0.86とよく似ています。全国では15:00と0.74なので、九州の外では作っていません。
- 500 m版と2ポイント以上違う500 m画素が、約20万のうち約60あります（桜島や九重の山頂、屋久島の南の海岸など）。桜島の山頂は500 m版のほうが約3.5ポイント高く、噴煙の可能性があるので、500 m版と両方を見てください。

**V2.0での変更：冬半年（11〜4月）の昼の低い雲を追加しました**
- ひまわり8・9号の毎日の画像（10:30、12:00、15:00。2020年11月〜2022年11月と2023年11月〜2026年11月の、11〜4月）から作りました。
- **冬と夏では、雲の多い所が違います。** 「同じ標高での差」の冬と夏の相関は、1度区画の中央値で0.40（九州0.53）です。九州の中でも山で違い、屋久島・背振・雲仙と多良では約0.7、大隅と英彦山では約0.3、九州山地・大崩と祖母・九重と阿蘇では−0.1〜−0.2で、**九州の中央部と東部では、夏の地図から冬の模様は分かりません**。九州の標高400 m以上で見えた低い雲は、1月は背振山地42%・屋久島49%に対し、尾鈴山は18%です。8月は尾鈴山32%が背振山地24%を上回り、順番が逆になります。夏の地図を、冬の雲の代わりに使わないでください。
- **雪の多い所は値がありません**（北海道、本州の日本海側、高い山など、陸の約53%）。九州はほぼ全域に値があります（標高1,400 m以上では92%の画素）。

**冬の地図の読み方**
- 総量どうし（`day_total_nov_apr` と `total_low_cloud_estimate`）は引き算できます。昼の年平均は、2つの平均で近似できます。`day_low_nov_apr` と `warm` は、時刻と作り方が違うので、引き算しないでください（8時は冬の太陽が低すぎるので、冬の地図には使っていません）。
- 冬は、上空の雲で隠れる観測が約34%で、夏（約50%）より少なく、見えた割合をより直接に使えます。
- 月で変わるのは、約8 kmより大きな模様と雲の量です。それより細かい模様は、どの月も冬半年の地図と同じです。
- 目視で確かめられた標高400 m以上の地点は5つで、誤差3.6ポイント（ずれ+2.5）と、低地より大きめです。この5地点では、月ごとの地図（誤差4.9）は、冬半年の地図に全国の季節変化を足したもの（4.9）と変わりません。山の月ごとの違いは、九州の日照の平年値とはよく合いましたが（1月の相関 −0.95、ほとんどが低地）、控えめに読んでください。
- **冬の夜の層はありません。** 同じ手順で夜の赤外の地図も作りましたが、目視（3時）を「冬の昼の総量＋全国共通の差」より良く言い当てるとは確かめられませんでした。冬は昼と夜の模様が似ていて（「同じ標高での差」の相関0.74、九州0.80）、冬の昼の総量に全国共通の差（−2ポイント）を足すと、3時の目視との誤差は47地点で3.5ポイント、九州の8地点で1.7ポイントです。冬の夜には、冬の昼の地図を使ってください。
- 森の下の雪が低い雲に数えられていないかは、雪の影響を受けにくい夜の赤外の判定と比べて確かめました。雪の印が2〜5%ある画素の「昼−夜」は、雪の印のない同じ標高の画素より0.6ポイント小さく、増えていませんでした。
- 検証で不合格の区画は1つです（北緯35度・東経140度から1度の範囲）。

**V1.9での変更：夜の低い雲を追加しました**
- **夜（午前1時半ごろ、5〜10月）の低い雲**を追加しました。Suomi-NPP、NOAA-20、NOAA-21の2023〜2026年の赤外画像から作りました。水の雲は、3.7 µmでは11.5 µmより冷たく見えるので、暗い夜でも見分けられます。
- **昼と夜では、雲の多い所が違います。** 昼は山の上ほど多く、夜は盆地や谷に多くなります。「同じ標高での差」の昼と夜の相関は0.23（九州0.37）です。昼の地図を、夜の雲の代わりに使わないでください。

**夜の地図の読み方**
- 1晩の中の一時刻だけです（日本時間0時50分〜2時40分に通過、中央値1時40分）。4年分で、平年値ではありません。
- **夜のあいだの変化は小さいことを確かめました**（ひまわり9号の赤外画像、2 km、5〜10月）。見えた低い雲の割合は、21時14.8%、1時40分15.7%、3時15.9%、日の出の1時間前15.8%です。九州の盆地9か所の平均も、1時40分から夜明け前までほぼ同じです（+0.2ポイント、95%区間 −0.9〜+1.2）。ただし人吉盆地は+2.9、中国・近畿・四国の盆地7か所は平均+3.6（9〜10月は+6.0）ポイント、夜明け前に増えます。
- 霧かどうか、地面に触れているかは分かりません。谷の霧も、山にかかる層雲も、同じ「低い雲」です。
- 観測の約43%は上空の雲で隠れます。`night_total` は、気象台の目視（3時）から決めた割合で、その分を足しています。離れた場所を比べる時や量を見る時は `night_total`、1つの山の中の違いは「同じ標高での差」を使ってください。
- 昼と比べる時は `night_total` と `total_low_cloud_estimate` を引き算してください。`night_low` と `warm` は、衛星も隠れた割合も違うので、引き算しないでください。
- まわりより200 m以上低い深い谷では、1〜2ポイント多めの可能性があります（月明かりの画像との比較）。
- 月で変わるのは、約8 kmより大きな模様と雲の量です。それより細かい模様は、どの月も5〜10月の地図と同じです。月ごとの細かい模様は、年を分けると再現しませんでした。
- 標高400 m以上で3時の目視と比べられたのは3地点だけで、すべて盆地です。南西諸島（3地点）では、月ごとの地図は5〜10月の地図より良いとは言えません（誤差6.0と4.5ポイント）。
- 製鉄所などの熱い所（沿岸の98画素）は、晴れた夜の観測が使えないので、夜の値はありません。
- 検証で不合格の区画は4つです（北緯44度・東経141度と143度、北緯38度・東経141度、北緯37度・東経138度から、それぞれ1度の範囲）。

**V1.8とV1.8.1での変更：朝と昼すぎの総量、調査地点の値を読み取る道具を追加しました**
- **V1.8の朝と昼すぎの総量は、V1.8.1で水準を直しました。** V1.8では、2つの平均が5〜10月の総量より平均0.5ポイント低くなっていました（「昼すぎ−朝」の差は同じ）。V1.8のこの層は使わないでください。作るのに使っていない空港64地点の通報（2020〜2025年）との誤差は、4.43から4.28ポイントに下がりました。
- **朝（9時）と昼すぎ（15時）の総量**：気象台の目視（9時と15時）で確かめました。40 km以内の地点を抜いた予測の誤差は、全国の144地点で2.4ポイント、九州の22地点で2.2ポイント、標高400 m以上の12地点で3.0ポイントです（V1.7の総量に全国平均の時刻の差を足すと、2.9、2.8、4.8）。「昼すぎ−朝」の地点間の相関は0.88です。南西諸島（5地点）では誤差が3.7ポイント、相関が0.57と劣ります。
- 昼すぎは、標高が上がるほど朝より低い雲が増えます（九州の平均で、200〜600 m +3.4、1,000〜1,500 m +9.4ポイント）。
- **`kiri_points.R` と `kiri_points.py`**：緯度経度の表（CSV）を渡すと、すべての層の値と使用上の注意を付けて返します。手元で動くので、位置を外に出さずに使えます。
- **九州の山の確認**：地図作りに使っていない日照時間の平年値（95地点）で、標高400 m以上の7地点の総量のずれは−0.5ポイント（95%区間 −1.8〜+0.9）でした。

**V1.7での変更：総量の推定を地域に合わせ、月ごとの地図を追加しました**
- 5〜10月は、観測の約50%で上空の雲が下を隠します。`warm` はその時刻を「低い雲なし」と数えるので、総量より大きく下回ります。そこで、気象台の人が目で見て記録した**下層雲量**（1973〜2019年、日本時間9・12・15時、144地点）を正解にして、隠れた時刻に低い雲がある割合を求めています。総量 ＝ `warm` ＋ `warm_high` × 割合。
- V1.6の割合は全国同じ式（0.570 ＋ 0.107 × 標高km、2 kmで頭打ち）でした。目視と比べると、九州では多め、南西諸島では少なめになっていました。V1.7では、まわりの地点（距離の重みの幅75 km）との差を足しました。
- **5〜10月の総量**：40 km以内の地点を抜いた予測の誤差は、九州の22地点で3.1→**2.1ポイント**（ずれ +2.6→+0.4）、全国の144地点で2.8→2.2ポイント。
- **月ごとの総量**：九州の22地点×6か月の誤差は2.7ポイント（5〜10月の地図をそのまま各月に使うと6.8）、全国では2.8ポイント（同じく5.1）。6か月の平均は、5〜10月の総量と一致します。

**月ごとの地図の読み方**
- 月で変わるのは、**約16 kmより大きな模様と、雲の量**です。それより細かい模様は、どの月も5〜10月の地図と同じです。月ごとの細かい違いも試しましたが、別の衛星（Terra・Aqua、2001〜2019年）との一致を上げなかったので、入れていません。
- 衛星の期間（5〜7月は5年分、8〜10月は7年分）と目視の期間（1973〜2019年）の両方を使っています。特定の年の値ではありません。
- 九州の標高400 m以上で、目視で確かめられた地点は2つだけで、月ごとの誤差は3.9ポイントです（全国の12地点では3.1ポイント）。日照時間で見ても、山の季節の差を少し小さく見せている可能性があります。
- **南西諸島（北緯30度より南）では、月ごとの地図は、5〜10月の地図より良いとは言えません**（5地点の誤差4.4と4.0ポイント）。

**どれを使うか**

| 調べたいこと | 使う層 |
|---|---|
| 1つの山の中の違い、同じ標高での違い | 「同じ標高での差」、100 m版、250 m版。九州は、昼の平均と総量の100 m版（夏と冬） |
| 全国や離れた山どうしの比較、雲の量そのもの | **総量の推定**。`warm_corrected` でも結論が変わらないか確かめてください |
| 梅雨・盛夏・秋の違い、開花期や成長期の雲 | **月ごとの総量の推定** |
| 朝と昼すぎの違い（雲の量として） | **朝と昼すぎの総量の推定**。何時に増えるかの細かい変化は1時間ごとの層 |
| 山の空気の乾きやすさ | `warm`。雨のない日だけの雲に分けても、良くなりませんでした（下の「精度」） |
| 冬の雲（常緑の植物の冬の日当たりや乾き、落葉期） | 冬半年と月ごとの総量（`day_total_nov_apr`、`day_total_nov`〜`day_total_apr`）。山の中の違いは、冬の「同じ標高での差」。冬の乾きには、夏の層ではなく冬の層を使ってください |
| シダなどの分布（公開の記録での試し） | まず5〜10月の総量。九州のコケシノブ科では、気候と標高の式に足すと予測が少し良くなりました（AUC 0.589→0.624、差の95%区間 +0.004〜+0.066、734格子）。冬と夜の層は、それ以上良くしませんでした。EarthEnv（1 km）との差はありません |
| 夜の雲（葉のぬれ、霧水、夜の冷え込みに関わる） | `night_total`。山の中の違いは、夜の「同じ標高での差」。昼の層とは別の変数として扱ってください |
| 標高と雲の関係 | 総量の推定は使わないでください。標高の傾きの一部は、式が入れたものです |

- `warm` は、上空の雲が多い地域や高い山ほど少なく出ます。合格した区画では、`warm` と総量の推定の順位の相関は0.82で、`warm` の上位25%に入る画素のうち、総量でも上位25%に入るのは約65%です。全国の分布モデルでは、どちらを使うかで結果が変わります。一方、「同じ標高での差」はほとんど変わりません（相関0.98）。
- 目視の「下層雲」は、雲の底が低い雲です。霧ではなく、地面に触れているかは分かりません。背の高い積乱雲も含みます（除くと低地の真値は約2ポイント下がります）。
- 標高1,946 mより上は、確かめた地点がありません（2,000 m以上は約6,800画素）。山の地点は盆地・高原・山頂で、斜面そのものではありません。地域のずれは、まわりの目視の地点だけから決めています。CloudSat・CALIPSO・EarthCAREから見積もった地域差は、低地の誤差を減らさなかったので使っていません。

**細かい地図（100 mと250 m）の読み方**
- 直接の観測ではなく**推定**です。全体の水準は500 m版（2020〜2026年、低い雲だけ）、約2.5 kmより細かい違いは、地形・Sentinel-2・MODISから機械学習で推定しました。MODISの画像は上空の雲も含み、年も違います（2001〜2021年）。近くの画素との差だけを使い、雲の量には使っていません。
- 細かい違いの大きさは小さめです。100 m版のV1.3.2からの変化は標準偏差0.21ポイント（最大3.6ポイント）で、500 m版の大きな模様は変わりません。
- 標高200 m以上の土地がほとんどない0.5°の区画（関東平野の一部、根釧台地など）は、100 m版と250 m版には入っていません。
- 農地・草地・岩場・市街地（品質が2）は、地形と500 m版だけの推定です。同じ500 m画素の中の森林の部分のLandsatを正解にすると、森林以外によるずれは平均0.0ポイント（95%区間 −0.2〜+0.3、30山域）で、森林以外が20〜50%の画素でも、雑音を補正した相関は0.91でした（森林は0.94）。近くに森林がない広い草原・農地と、標高2,500 m以上の岩場・草地は確かめていないので、500 m版を使ってください。
- 昼すぎの250 m版は、2.5〜10 kmの範囲の差を、VIIRSと比べて九州で約3割、ほかの地域で約4割小さく見せています。場所の順位は使えますが、差の大きさは控えめな値です。
- 250 m版の時刻は場所で変わります。衛星が真上を通るのは、日本時間で北海道東部の12時20分ごろから奄美の13時40分ごろまで（中央値13時）、日による幅は前後約15分です。同じように、100 m版に使ったTerraは10時20分〜11時10分ごろ（中央値10時40分）です。検証に使ったVIIRSの画素は375 mなので、それより細かい所は確かめていません。
- 朝の100 m版と昼すぎの250 m版の引き算は、作り方と正解が違うので、小さな差には意味を持たせないでください。時刻の比較には1時間ごとの層を使ってください。

**1時間ごとの層（何時に雲が来るか）**
- 韓国の静止気象衛星GK2Aの0.5 km画像（2023年8月〜2026年10月の5〜10月、8〜15時の毎正時）から作りました。5〜7月は3年分、8〜10月は4年分です。上の500 m版の層とは期間も基準も違うので、値を混ぜて引き算しないでください。5〜10月のどれかの月に雪が残る画素（標高の高い山地の4.5%）は値なしです。
- `low_0800`〜`low_1500` は各時刻の頻度、`afternoon_minus_morning` は13・14・15時の平均から8・9・10時の平均を引いた差です。正なら昼すぎに多く、負なら朝に多い所です。最後の層は、その差から、まわりの同じ標高の平均を引いたものです。
- 再現性：日付を2組に分けた「昼すぎ−朝」（同じ標高での差）の相関は中央値0.70でした。別の衛星（ひまわり、V1.3）の「15時−8時」とは、日当たりの影響を除いても平均0.86で合い、72区画すべてで同じ向きでした。
- 合格は72区画中59区画です（日付の2組の相関が0.5以上で、ひまわりと同じ向き）。不合格は、北海道の北部・東部と南西諸島に多くあります。
- 直した後も、12時と15時には、標高200 m以上の約1%の画素（中部山岳の険しい斜面に多い）で、GK2Aがひまわりより5ポイント以上高くなっています。10ポイント以上高い画素は411です。7〜8月の昼すぎに集中し、残雪では説明できません。どちらが正しいかは確かめていないので、このような山の昼すぎの値は、まわりの平均で使ってください。
- 地上の観測：標高400〜1,350 mの湿度計102地点では、標高などをそろえると、昼すぎの雲が朝より10ポイント多い地点ほど、飽差の「昼すぎ−朝」が0.33 kPa（95%区間 0.19〜0.45）小さい関係がありました。ただし、雲の量そのものも考えに入れると0.14 kPa（0.01〜0.26）に下がり、予測の改善はわずかです。時刻の情報は、雲の量と一緒に使ってください。

**精度**

| 対象 | 確かめた相手 | 結果 |
|---|---|---|
| 10:30（500 m） | Landsat、製品づくりに使っていない12山域の森林 | 差の相関 約5 km 0.45、約2.5 km 0.36（V1.3.1は0.41と0.32、V1.2は0.31と0.26） |
| 10:30（500 m） | Landsat、以前から使っている17山域 | 約5 km 0.57、約2.5 km 0.44 |
| 10:30（100 m） | Landsat、一度も使っていない14山域 | 約2.5 km 0.426（標高だけなら0.311）、500 m画素の中 0.280。Landsatの雑音を補正すると0.87 |
| 昼すぎ（250 m） | VIIRS（別の衛星・別の年）、一度も使っていない14山域 | 約2.5 km 0.586（標高だけなら0.395）、500 m画素の中 0.551。VIIRSの雑音を補正すると0.87 |
| 12:00・15:00 | VIIRS（13:30ごろ、2020〜2026年の5〜10月、1,615場面） | 「同じ標高での差」の相関の平均0.79、72区画すべてで同じ向き。V1.3.1の8:00の地図とは0.17しか合わず、時刻の違いも表している |
| 8:00（ひまわりだけ） | GK2A（同じ日どうし、V1.3で確認） | 相関の平均0.92、74区画すべてで一致 |
| 1時間ごとの層 | 気象台など149地点の日照計（5〜8月） | 「晴れ」の時の日照は晴天の91〜93%、「低い雲」の時は29〜37% |
| `warm` | 気象庁の山の湿度計99地点（V1.3で確認） | 標高をそろえても、低い雲が10ポイント多い地点ほど、雨のない昼の飽差（空気の乾き）が0.35 kPa小さい |
| `warm` と同じ数え方の割合（全部の日） | 標高400 m以上の湿度計102地点、雨のない日の昼の飽差（5〜10月、2024〜2026年。雲は飽差と違う年） | 標高・位置・海からの距離だけで予測した誤差0.197 kPaが、低い雲の割合を足すと0.140に下がる（差 −0.057、95%区間 −0.080〜−0.028）。雨のない日だけの割合では0.153。九州の低地中心の99地点では改善を確かめられない |
| 総量の推定（5〜10月） | 気象台の目視の下層雲量、144地点。40 km以内の地点を抜いて予測 | 誤差2.2ポイント、ずれ0.0（V1.6の式では2.8、+0.7）。九州22地点 2.1ポイント、+0.4。標高400 m以上の12地点 2.1ポイント、−0.6 |
| 総量の推定（月ごと） | 同じ144地点×6か月、同じ方法 | 誤差2.8ポイント。九州2.7、標高400 m以上3.1、南西諸島4.4 |
| 総量の推定（朝9時・昼すぎ15時） | 同じ144地点、同じ方法 | 誤差2.4ポイント。九州2.2、標高400 m以上3.0、南西諸島3.7 |
| 総量の推定（朝9時・昼すぎ15時） | 空港64地点の通報、2020〜2025年の5〜10月（作るのに使っていない。雲層の階級からの近似） | 誤差4.3ポイント。「昼すぎ−朝」の誤差1.9ポイント（全国共通の差なら2.5）、相関0.77 |
| 夜の判定 | 空港52地点の通報（2024〜2026年。判定は2023年だけで決めた） | 「低い雲」と「晴れ」の時の下層雲量の差0.43。昼の版（15時、同じ空港・同じ年）は0.36。九州8空港は0.47と0.40 |
| 夜の「同じ標高での差」 | 月明かりの画像（DNB、別の原理、同じ晩。2024〜2026年） | 相関の平均0.60、74区画すべてで正。満月に近い晩と街の明かりのない画素だけなら0.72（九州0.70） |
| 夜の「同じ標高での差」 | 日付の2組 | 相関の中央値0.76（九州0.72）、74区画すべてで正 |
| 夜の総量 | 気象台の目視（3時、1973〜2019年）、76地点。40 km以内の地点を抜いて予測 | 誤差3.1ポイント（昼の総量に全国共通の差を足すと4.4）。九州8地点2.5（4.5）。月ごとは3.9、九州3.6 |
| 夜−昼 | 山の上の3地点（雲仙岳・伊吹山・剣山）の目視（21時。作るのに使っていない） | 目視 −8.6ポイント、地図 −8.0ポイント（平均）。盆地の3地点（長野・松本・飯田、3時）は +7.0 と +6.3 |
| 冬の「同じ標高での差」 | 日付の2組 | 相関の中央値0.92（九州0.92）、44区画すべてで正 |
| 冬の「同じ標高での差」 | EarthEnv（NASAの衛星MODIS、2000〜2014年の11〜4月、1 km。すべての雲） | 10 km以内の差の相関0.70（九州0.66）。夏の地図では0.50（0.51） |
| 冬の総量 | 気象台の目視（9・15時、11〜4月、1973〜2019年）、88地点。40 km以内の地点を抜いて予測 | 誤差2.2ポイント（夏の総量に全国共通の差を足すと6.0、EarthEnvと標高にまわりの地点の差を足すと3.0）。九州22地点 2.2（4.9、2.7） |
| 冬の月ごとの総量 | 同じ目視、93地点×6か月、同じ方法 | 誤差2.8ポイント（冬半年の地図に全国の季節変化を足すと4.1）。九州22地点 3.2（4.4） |
| 冬の総量（九州） | 日照時間の平年値1991〜2020年（作るのに使っていない95地点） | 場所の違いの予測誤差は、雲なし3.3 → 1.5ポイント（夏の地図では3.4、EarthEnvでは1.4）。1月の地点間の相関 −0.95。標高400 m以上の7地点の量のずれ −0.5ポイント（95%区間 −2.0〜+1.0） |
| 冬の細かい模様（500 m） | Landsat 8・9号（11〜4月、2013〜2026年）、九州15山域の森林 | 雑音を補正した相関：2.5〜10 km 0.90（夏の地図0.73、EarthEnvの冬0.76）、500 m〜2.5 km 0.67（0.68、0.50） |
| 冬の100 m版（九州） | 同じLandsat、学習に使っていない6山域（九州4） | 周囲約2.5 kmとの差0.320（冬の500 m版0.225、夏の100 m版0.263、標高だけ0.193）。雑音を補正すると0.87。別の数え方（CFMask）では0.377（0.289、0.364、0.326） |
| 冬の100 m版（九州、昼の平均） | VIIRS（13時半ごろ、11〜4月、2020〜2026年。作るのに使っていない）、九州15山域 | 周囲約2.5 kmとの差0.513（冬の500 m版0.435、夏の100 m版0.430、標高だけ0.339）。15山域すべてで500 m版より良い（差 +0.077、95%区間 +0.061〜+0.093）。雑音を補正すると0.79 |
| 夏の昼の平均の100 m版（九州） | Landsat（10:30）とVIIRS（13:30）の平均、九州7山域 | 0.661（500 m版0.601、10:30の100 m版0.644、昼すぎの250 m版0.640、標高だけ0.492）。500 m版との差 +0.061（+0.047〜+0.079）、7山域すべて。雑音を補正すると0.95 |
| 冬の総量と冬の乾き | 気象庁の湿度計、11〜4月の9・15時の飽差（2023〜2026年） | 標高400 m以上の32地点：標高・位置・海からの距離だけで予測した誤差0.073 kPaが、冬の総量を足すと0.046に下がる（差 −0.027、95%区間 −0.043〜−0.012）。九州99地点 0.046→0.041（−0.0045、−0.0085〜−0.0004）。夏の総量では下がらない。EarthEnvの冬と同じくらい。降水のない日だけでは、はっきりしない |
| 冬の判定 | 空港54地点の通報（15時、2024〜2026年） | 「低い雲」と「晴れ」の時の下層雲量の差0.39（九州0.42） |
| 総量の推定（九州の山） | 日照時間の平年値1991〜2020年（作るのに使っていない95地点。うち400 m以上7地点） | 低地で決めた関係から逆算したずれ −0.5ポイント（−1.8〜+0.9）。日照の場所の違いの予測誤差は、雲なし1.8、V1.7の総量1.1ポイント |
| 森林以外の土地（10:30、500 m版と100 m版） | 同じ500 m画素の中の森林の部分のLandsat、30山域 | ずれの平均0.0ポイント（95%区間 ±0.3以内） |
| 500 m版の区画の合否 | 日付の2分割とSentinel-2 | 山のある緯度経度1°の74区画中73区画が合格 |

- Landsatの12山域と17山域、VIIRSは、2つの衛星を合わせるかどうかの判断に使いました。12:00と15:00は、GK2Aの誤りを直す前の試験では合格せず、直した後に同じ手順と基準で合格しました。まったく触れていない山での値は、少し低くなる可能性があります。
- GK2AとVIIRSの比較は、ひまわりと同じ太陽・同じ日の雲を見ています。雲の場所は確かめられますが、共通の誤判定は見つけられません。0.92や0.79は「正確さ92%、79%」ではありません。
- 日照計の地点はほとんどが平地です（標高400 m以上は10地点）。「低い雲」と判定した時刻の24〜35%（時刻による）では、前後1時間の半分以上で日が差していました。
- 湿度計の関係は、雲が乾きを止める効果の大きさではありません。数十km離れた地点どうしの違いでは、気候データCHELSAに足す情報は確かめられませんでした。
- 区画の合否の基準は、日付を2組に分けた相関が0.5以上で、Sentinel-2との相関の95%区間が0より上であることです。
- 早朝（6・7時）と夕方（16・17時）の層も試しましたが、決めておいた基準に届かなかったので、入れていません。
- 表は `validation_*.csv` にあります。

**使うときの注意**
- まず、品質ファイルの第1層が1（合格）の所に絞ってください。
- 5〜10月は観測の約50%が上空の雲で隠れ、`warm` では「低い雲なし」と数えています。`warm_corrected` に替えても結論が変わらないか確かめてください。2つの層の順位の相関は0.96ですが、`warm` の上位25%に入る画素のうち、`warm_corrected` でも上位25%に入るのは約4分の3です。1時間ごとの層も、隠れた時刻を「低い雲なし」と数えています。
- **「隠れた」時刻を晴れと同じに扱わないでください。** 目視の記録では、隠れた時刻の約6割（低地）〜7割（1,000 m以上）に低い雲があります。日照計では、隠れた時刻の日照（晴天の28〜36%）は、低い雲の時刻と同じくらい少なくなっていました。
- 1画素の値ではなく、まわりの数画素の平均を使うと安全です。500 m版で確かめられた細かさは、九州の山で約2.5 kmです。
- 夜の層のほかは、昼だけです。昼の層は、12〜7月が5年分、8〜11月が7年分で、平年値ではありません。2022年12月〜2023年7月は含みません。
- ★の層と、年・季節・風向き別の層を引き算しないでください（★だけに2機目の細かい差が入っています）。
- 100 m版は朝10:30だけ、250 m版は昼すぎだけに使ってください。
- 湖の上の値も含みます（500 m版）。
- 斜面が雲の中に入る時刻を、この雲の判定とふもとの気温・湿度から当てる試みは、基準に届きませんでした。霧の頻度や霧水の量には換算できません。

## English
Share of observations with visible low cloud. The daytime maps come from Himawari-8 (August 2020 – November 2022) and Himawari-9 (August 2023 – November 2026) images four times a day (08:00, 10:30, 12:00, 15:00 JST); the May–October layers also use the Korean satellite GK2A. The "equal-elevation difference" layers subtract the mean of the surrounding land at the same elevation, so cloud and elevation can be separated in ecological analyses.

- **New in V2.1: daytime cloud of Kyushu at 100 m for both half-years.** For Kyushu and the islands around it (27–35° N, 128.5–132.5° E), `kiri_slope_cloud_100m_kyushu_may_oct.tif` (`day_low_may_oct`, `day_total_may_oct`) and `kiri_slope_cloud_100m_kyushu_nov_apr.tif` (`day_low_1030_nov_apr`, `day_low_nov_apr`, `day_total_nov_apr`) hold the daytime mean of visible low cloud and the total estimate on the same grid, each with an equal-elevation difference and a quality file (winter: 1 forest, checked method; 2 other land, unchecked; 3 forest estimated from terrain and the 500 m map only; 4 value of the 500 m map. Summer: 1–3 as in `kiri_slope_cloud_100m_quality.tif`; 4 value of the 500 m map). All V2.0 files are unchanged.
- **Winter 100 m:** against winter Landsat images (November–April, 2013–2026) the 500 m winter map is good for patterns of 2.5–10 km (0.90 after correcting for noise, 15 mountain areas of Kyushu; summer map 0.73, EarthEnv winter 0.76), but finer than 2.5 km it was no better than the summer map (0.67 and 0.68). The new map estimates the fine differences from terrain and winter images of Sentinel-2 and MODIS (2001–2019). In six areas not used for training, the correlation with Landsat within ~2.5 km is 0.320 (500 m winter map 0.225, published 100 m map of summer mornings 0.263, elevation alone 0.193), or 0.87 after correcting for noise. With another cloud mask of the same images (USGS CFMask) the gain over the 100 m summer map is small (0.377 against 0.364) and absent in the four areas of Kyushu. Against VIIRS at about 13:30, a satellite and an hour not used for the map, the daytime layer reaches 0.513 in the 15 areas (500 m winter map 0.435, better in all 15; 100 m summer map 0.430); in the four Kyushu areas not used for training 0.536 against 0.456 and 0.465.
- **Summer 100 m:** the fine differences are 0.40 times those of the published 10:30 map (100 m) plus 0.44 times those of the early-afternoon map (250 m); the weights follow from the hourly patterns of Himawari, not from the references. Against the mean of Landsat (10:30) and VIIRS (13:30) in seven areas of Kyushu it reaches 0.661 (500 m map 0.601, 10:30 map 0.644, early-afternoon map 0.640), better in all seven.
- **Reading the 100 m maps of Kyushu:** amounts are as good as in the 500 m maps, not better (500 m means of the winter map differ by 0.26 points, standard deviation); what improves is the order of nearby pixels, and these differences are small (about 0.4 points, standard deviation). The two totals can be subtracted; do not subtract the two `day_low_` layers (other hours and methods). The winter layer was trained at 10:30 JST; its daytime layers use the 10:30 fine pattern multiplied by 0.91, because in Kyushu the fine patterns of 10:30 agree with those of 12:00 and 15:00 (0.97 and 0.86 after correcting for noise). Over Japan 15:00 agrees less (0.74), so the map is made for Kyushu only. About 60 of 200,000 pixels of 500 m differ by more than 2 points from the 500 m map (summits of Sakurajima and Kuju, south coast of Yakushima); on Sakurajima the 500 m map is about 3.5 points higher, possibly volcanic plume.
- **Winter cloud and winter dryness:** at 32 humidity stations above 400 m with little snow, adding the winter total to elevation, position and distance from the sea lowers the error of predicted November–April vapour pressure deficit (09:00 and 15:00 JST, 2023–2026) from 0.073 to 0.046 kPa (difference −0.027, 95% interval −0.043 to −0.012); at 99 stations of Kyushu from 0.046 to 0.041. The May–October total does not lower it; EarthEnv winter cloud does about as well. On days without precipitation alone the gain is not certain. In a test with public records of filmy ferns (Hymenophyllaceae), the May–October total added to climate and elevation in Kyushu (AUC 0.589 to 0.624), the winter and night layers added nothing more, and kiri was not better than EarthEnv.
- **V2.0: the cold half of the year (November–April) by day.** From the same daily Himawari images at 10:30, 12:00 and 15:00 JST (five years for December–April and seven for November, 2020–2026). `kiri_slope_cloud_500m_nov_apr_day.tif` holds the share of looks with visible low cloud (`day_low_nov_apr`), the share hidden by high cloud (`day_high_nov_apr`, about 34%, against 50% in May–October) and the total estimate (`day_total_nov_apr`, fitted to observers' low cloud at 09:00 and 15:00 JST); there are also six monthly totals, the equal-elevation difference and a quality file (band 2: largest monthly share of looks with a snow mark, 255 where there are too few looks). **Winter cloud sits in other places than summer cloud:** the equal-elevation patterns of the two half-years correlate at 0.40 (median of one-degree cells; Kyushu 0.53). Within Kyushu it is about 0.7 on Yakushima, Sefuri and Unzen–Tara, about 0.3 on Osumi and Hikosan, and −0.1 to −0.2 in the Kyushu Mountains, Sobo–Okue and Kuju–Aso: in central and eastern Kyushu the summer map says nothing about the winter pattern. In Kyushu above 400 m, visible low cloud in January is 42% on the Sefuri mountains and 49% on Yakushima but 18% on Osuzu; in August Osuzu (32%) has more than Sefuri (24%). Places with much snow (Hokkaido, the Sea of Japan side of Honshu, high mountains; about 53% of the land) have no value; Kyushu is almost complete.
- **Accuracy of the winter maps:** two halves of the dates 0.92; correlation with EarthEnv (MODIS, 2000–2014, November–April, 1 km) for differences within 10 km 0.70, against 0.50 for the May–October map; at 88 weather stations, predicted without those within 40 km, mean error 2.2 points (6.0 for the May–October total plus a national difference, 3.0 for EarthEnv plus elevation plus interpolation), Kyushu 2.2 (4.9 and 2.7); months 2.8. Sunshine normals of 1991–2020 at 95 stations in Kyushu, not used for the maps: the error of predicted sunshine falls from 3.3 to 1.5 points (3.4 with the May–October map, 1.4 with EarthEnv); offset of the total above 400 m (7 stations) −0.5 points (95% interval −2.0 to +1.0). Snow under trees was not counted as cloud: where the snow mark is 2–5%, day minus night is 0.6 points smaller, not larger, than on snow-free land at the same elevation. One of 44 cells failed (35° N, 140° E). Only five stations lie above 400 m (error 3.6, bias +2.5); there the monthly maps (4.9) are not better than the winter half-year map plus a national difference of the month (4.9).
- **Winter nights:** a thermal night map was made for November–April with the V1.9 method, but it did not predict the observers at 03:00 JST better than the winter daytime total plus a national difference (−2 points; error 3.5 points at 47 stations, 1.7 at 8 stations in Kyushu), so it is not included. In winter day and night patterns are alike (0.74, Kyushu 0.80): use the winter daytime maps for winter nights.
- **Which layers to combine:** `day_total_nov_apr` and `total_low_cloud_estimate` can be subtracted or averaged; do not subtract `warm` from `day_low_nov_apr` (other hours and methods).

- **V1.9: low cloud at night (about 01:30 JST, May–October).** Made from thermal images (375 m) of Suomi-NPP, NOAA-20 and NOAA-21, 2023–2026: water cloud looks colder at 3.7 µm than at 11.5 µm. `kiri_slope_cloud_500m_night.tif` holds the share of looks with visible low cloud (`night_low`), the share hidden by high cloud (`night_high`) and the total estimate (`night_total`, fitted to observers' low cloud at 03:00 JST); `kiri_slope_cloud_500m_night_by_month.tif` holds six monthly totals. **Cloud sits in other places at night than by day:** by day it increases up the slopes, at night it is frequent in basins and valleys; the equal-elevation patterns correlate at only 0.23 (Kyushu 0.37), so the daytime maps cannot stand in for the night. The rule was fixed on 2023. Checks: at 52 airports in 2024–2026 the reported low cloud differed by 0.43 between looks called low and clear (0.36 for the daytime product); against moonlit images of the same nights, a different principle, the equal-elevation differences correlate at 0.60, positive in all 74 cells (0.72 on nights near full moon without town light; Kyushu 0.70); between two halves of the dates 0.76; at 76 weather stations, predicted without those within 40 km, the total has a mean error of 3.1 points (4.4 for the daytime total plus a national shift; Kyushu 2.5 and 4.5), the months 3.9. Observers at three mountain stations (Unzen, Ibuki, Tsurugi), not used for the map, saw 8.6 points less low cloud at 21 h than by day; the map gives 8.0 less. All daytime maps are the same as in V1.8.1.
- **Reading the night maps:** one time of the night only (passes between 00:50 and 02:40 JST, median 01:40). Himawari-9 thermal images (2 km) show that the night changes little: visible low cloud 14.8% at 21:00, 15.7% at 01:40, 15.9% at 03:00 and 15.8% one hour before sunrise; nine basins of Kyushu +0.2 points from 01:40 to dawn (95% interval −0.9 to +1.2). Fog does increase towards dawn in the Hitoyoshi basin (+2.9) and in seven basins of Chugoku, Kinki and Shikoku (+3.6, in September–October +6.0). Four summers, not a climatological normal. The maps do not tell whether cloud touches the ground: valley fog and stratus on mountains are both "low cloud". About 43% of the looks are hidden by high cloud; use `night_total` for amounts and distant places, the night equal-elevation difference within a mountain. To compare with the day subtract `total_low_cloud_estimate` from `night_total`, not `warm` from `night_low`. Deep valleys (200 m or more below their surroundings) may be 1–2 points too high. Months differ only in amount and in patterns broader than about 8 km; finer monthly patterns did not repeat between years. Only three stations above 400 m, all in basins, had 03:00 reports. South of 30° N the monthly night maps are not better than the May–October night map. Four one-degree cells failed the check (quality 3). Very hot places (98 pixels, mostly coastal steelworks) have no night values.
- **V1.8.1: the level of the morning and early-afternoon totals.** In V1.8 the two times were estimated separately, so their mean differed slightly from the May–October total (0.5 points on average, standard deviation 1.0). Now `total_0900` and `total_1500` average exactly to `kiri_slope_cloud_500m_total_estimate.tif`; their difference is unchanged (except where a value would leave 0–100%). Please replace the V1.8 layer. At 64 airports not used for the maps (reports of 2020–2025, cloud amount approximated from layer classes, mostly lowland) the error fell from 4.43 to 4.28 points, and the error of the afternoon-minus-morning difference is 1.91 points against 2.50 for a national mean change (correlation 0.77). 
- **Dryness of the air in the mountains:** at 102 humidity stations above 400 m, adding the share of low cloud (counted as in `warm`, from other years than the humidity) to elevation, position and distance from the sea lowers the error of predicted daytime vapour pressure deficit on rain-free days from 0.197 to 0.140 kPa (difference −0.057, 95% interval −0.080 to −0.028). Counting cloud on rain-free days only is not better (0.153). At 99 mostly lowland stations in Kyushu no improvement could be confirmed.
- **V1.8: morning and early-afternoon totals, and a tool to read the maps at survey points.** `kiri_slope_cloud_500m_total_morning_afternoon.tif` gives the total low-cloud estimate at 09:00 and 15:00 JST (`total_0900`, `total_1500`; May–October). Predicting each weather station without those within 40 km, the mean error is 2.4 percentage points over Japan, 2.2 in Kyushu and 3.0 at 12 stations above 400 m (2.9, 2.8 and 4.8 when a national mean change of the day is added to the V1.7 total); the correlation of the afternoon-minus-morning difference between stations is 0.88. In the Nansei Islands it is weaker (error 3.7, correlation 0.57). `kiri_points.R` and `kiri_points.py` add all layers and cautions to a table of coordinates on your own computer. Sunshine normals of 1991–2020 at 95 stations in Kyushu, not used for the maps, put the offset of the total above 400 m (7 stations) at −0.5 points (95% interval −1.8 to +0.9).
- **V1.7: the total low-cloud estimate is adjusted by region, and there is one map for each month.** `kiri_slope_cloud_500m_total_estimate.tif` (band 1 total, band 2 the part estimated under high cloud) adds the low cloud hidden under high cloud, which covers about half of the May–October looks: total = `warm` + `warm_high` × share. The share comes from low-cloud amounts recorded by eye at 144 Japanese weather stations (1973–2019; 09, 12 and 15 JST). In V1.6 it was 0.570 + 0.107 × elevation in km (constant above 2 km) everywhere, which was too high in Kyushu and too low in the Nansei Islands; V1.7 adds the difference seen at surrounding stations (Gaussian weights, 75 km). Predicting each station without those within 40 km, the mean error falls from 2.8 to 2.2 percentage points over Japan and from 3.1 to 2.1 in Kyushu (bias +2.6 to +0.4).
- **Monthly maps (`kiri_slope_cloud_500m_total_by_month.tif`, `total_may` to `total_oct`):** mean error 2.8 points over Japan and 2.7 at 22 stations in Kyushu (5.1 and 6.8 when the May–October map is used for every month). Their mean equals the May–October total. Only the amount and patterns broader than about 16 km change from month to month; finer detail is the same in every month, because month-specific detail did not agree better with Terra and Aqua images of 2001–2019. In Kyushu only two stations lie above 400 m (monthly error 3.9 points). South of 30° N the monthly maps are not better than the May–October map (4.4 against 4.0 points at five stations).
- **Which layer to use:** within one mountain or at equal elevation, use the equal-elevation difference and the 100 m and 250 m maps. To compare distant regions or mountains, or for the amount itself, use the total estimate and repeat with `warm_corrected`. Do not use the total estimate to study how cloud changes with elevation: part of its elevation trend comes from the formula. `warm` is too low where high cloud is frequent; across the checked cells its rank correlation with the total is 0.82 and about 65% of its top quarter stays in the top quarter. Differences at equal elevation hardly change (0.98). Above 1,946 m no station was available, and the stations are basins, plateaus and summits rather than slopes. Observers' low cloud is cloud with a low base, including cumulonimbus; it is not fog. The regional adjustment uses the stations only; regional differences estimated from CloudSat, CALIPSO and EarthCARE did not reduce the error in the lowlands and are not included. For the rainy season, midsummer or autumn, use the monthly maps.
- **V1.5:** the 100 m map (10:30) was sharpened with daily 250 m images of the Terra satellite (MODIS, 2001–2019), and an early-afternoon map at 250 m was added from the Aqua satellite (MODIS, 2003–2021, passing at about 13:00 JST: from about 12:20 over eastern Hokkaido to 13:40 over Amami, give or take 15 minutes). In 14 mountain areas never used before, the 100 m map reaches 0.426 against Landsat within ~2.5 km (V1.3.2: 0.409), and the 250 m map 0.586 against VIIRS (500 m product 0.459, 10:30 map 0.526).
- **Reading the fine maps (100 m and 250 m):** they are estimates, not direct observations. The level comes from the 500 m product (2020–2026, low cloud only); differences finer than about 2.5 km are estimated by machine learning from terrain, Sentinel-2 and MODIS. MODIS images include high cloud and cover other years, so only differences between nearby pixels are used. The fine differences are small: the 100 m map changed by 0.21 points (standard deviation; at most 3.6) from V1.3.2. Half-degree blocks with almost no land above 200 m (parts of the Kanto plain, the Konsen plateau) are not included. Land without trees (quality 2) rests on terrain and the 500 m product alone; judged by the forested part of the same 500 m pixel in 30 mountain areas, its mean offset is 0.0 points (95% interval −0.2 to +0.3). Wide open land without forest nearby and open land above 2,500 m are unchecked: use the 500 m product there. The VIIRS pixels used for checking are 375 m, so finer detail in the 250 m map is unchecked. Against VIIRS the 250 m map understates contrasts at 2.5–10 km by about 30% in Kyushu and 40% elsewhere; use it for ranks rather than for the size of differences. Do not read meaning into small differences between the two fine maps; use the hourly layers to compare hours.
- **Two satellites in the May–October 500 m layers.** `warm`, `warm_corrected`, `warm_0800`, `warm_1030`, `warm_1200`, `warm_1500` and the equal-elevation difference combine Himawari with the Korean satellite GK2A: the broad level is that of Himawari, and differences finer than about 10 km are mixed half and half. In 4.5% of the mountain pixels, mostly high mountains with late snow, the values are from Himawari alone. The annual, seasonal and wind-direction layers and `warm_high` are Himawari only; do not subtract them from the combined layers.
- **Hourly layers (`kiri_slope_cloud_hourly_500m.tif`):** low-cloud frequency at each full hour from 08:00 to 15:00 JST, from GK2A alone (May–October, August 2023 – October 2026: three years for May–July, four for August–October); `afternoon_minus_morning` is the mean of 13–15 h minus the mean of 8–10 h, followed by its equal-elevation difference. Pixels with snow in any of these months (4.5% of the mountain pixels, at high elevation) have no value. The period differs from the other layers, so do not subtract one from the other. Split-half correlation of the afternoon-minus-morning pattern has a median of 0.70; it agrees with Himawari (15:00 minus 08:00, V1.3) in all 72 cells (mean 0.86 after removing elevation and sun angle). 59 of 72 cells pass; failures are mostly in northern and eastern Hokkaido and the Nansei Islands. After the correction, about 1% of the pixels at or above 200 m, mostly steep slopes in central Japan, are still 5 or more points higher than Himawari at 12:00 and 15:00 (411 pixels: 10 or more), mainly in July and August afternoons; snow does not explain this and it is not known which satellite is right, so use averages over several pixels there. At 102 humidity stations between 400 and 1,350 m, 10 points more cloud in the afternoon than in the morning went with a 0.33 kPa (95% interval 0.19–0.45) smaller afternoon-minus-morning vapour pressure deficit; with mean cloud amount also in the model this falls to 0.14 kPa (0.01–0.26) and prediction hardly improves. Use timing together with cloud amount.
- **Values:** multiply by 0.0001 to get a fraction (terra in R does this by itself). Nodata: 65535 (frequency), −32768 (difference and hourly layers). EPSG:4326, Cloud Optimized GeoTIFF.
- **Main layers:** `warm` (May–October) and `day_low_nov_apr` (November–April). The annual, DJF and MAM layers of `kiri_slope_cloud_500m.tif` are for reference only because of snow.
- **Quality:** use areas with check = 1 (500 m, hourly) or 1 = forest (100 m and 250 m).
- **Accuracy, 10:30:** correlation with Landsat for local differences, 500 m: 0.45 (~5 km) and 0.36 (~2.5 km) in 12 new mountain areas; 0.57 and 0.44 in the 17 areas used before. 100 m: 0.426 within ~2.5 km in 14 areas never used before (elevation alone 0.311; 0.87 after correcting for Landsat noise). Both sets of areas of the 500 m test and the VIIRS data were used to decide whether to combine the satellites, so values in untouched mountains may be somewhat lower. The 12:00 and 15:00 mix failed its test before the GK2A errors were corrected and passed the same test with the same criteria afterwards.
- **Accuracy, early afternoon (250 m):** correlation with VIIRS 0.586 within ~2.5 km and 0.551 within 500 m pixels in 14 areas never used before (elevation alone 0.395 within ~2.5 km; 0.87 after correcting for VIIRS noise).
- **Accuracy, 12:00 and 15:00:** mean correlation 0.79 with VIIRS at about 13:30 (May–October 2020–2026, 1,615 scenes) for differences at equal elevation, positive in all 72 cells; only 0.17 for the V1.3.1 08:00 map, so the hours do differ as they should.
- **Accuracy, 08:00 (Himawari alone, checked with V1.3):** mean correlation 0.92 with same-day GK2A images, 74 of 74 cells.
- **Hourly layers against sunshine recorders** at 149 weather stations (May–August, mostly lowland): sunshine was 91–93% of the clear-sky value when the satellite said clear and 29–37% when it said low cloud. In 24–35% of the low-cloud cases, depending on the hour, the sun still shone for more than half of the surrounding two hours.
- **Humidity (checked with V1.3):** at 99 JMA stations at or above 400 m, places with 10 percentage points more low cloud had a 0.35 kPa lower rain-free daytime vapour pressure deficit at equal elevation. This is an association, not the drying prevented by cloud. For differences between stations tens of kilometres apart, no information beyond the CHELSA climate data could be confirmed.
- **Pass or fail:** 73 of 74 one-degree mountain cells passed (split-half correlation ≥ 0.5 and a positive 95% interval for the correlation with Sentinel-2).
- GK2A, VIIRS and Himawari see the same sun and largely the same days, so shared errors would not show. Correlations are not percentages of correct pixels. Early-morning (06–07 h) and evening (16–17 h) layers were tried but missed the preset criteria and are not included.
- **Times hidden by high cloud are not sunny times:** sunshine then (28–36% of clear sky) was as low as under low cloud.
- **Limits (daytime layers):** five years for May–July and seven for August–October, not a climatological normal. Low cloud hidden under high cloud (about 50% of May–October observations) is counted as absent in all layers except `warm_corrected`, which leaves those times out. Repeat analyses with `warm_corrected`: the rank correlation of the two layers is 0.96, but only about three quarters of the pixels in the top quarter of `warm` stay there. Averages over a few pixels are safer than single-pixel values. The effective detail of the 500 m product is about 2.5 km (tested in Kyushu). Use the 100 m map for 10:30 only and the 250 m map for the early afternoon only. Lakes are included in the 500 m product. An attempt to tell when slopes are inside cloud, from this cloud test and lowland temperature and humidity, did not meet its preset criteria. The values cannot be converted to fog frequency or fog water.

## Use / 使い方
`example.R` (terra), `example.py` (rasterio)

Values at your survey points / 調査地点の値：`Rscript kiri_points.R points.csv out.csv` or `python kiri_points.py points.csv out.csv` (columns `lon`, `lat`; optional `uncertainty_m`). The coordinates stay on your computer. 列は `lon`、`lat`（任意で `uncertainty_m`、位置の誤差m）。

## License and citation / ライセンスと引用
CC BY 4.0. Keep the notices in `ATTRIBUTION.md`. 出典表記（`ATTRIBUTION.md`）を必ず残してください。

> zuizui0223 (2026) kiri slope cloud V2.1: low-cloud frequency on the mountain slopes of Japan by day through the year and at night from May to October (500 m, 250 m and 100 m). https://github.com/zuizui0223/kiri/releases/tag/slope-cloud-v2.1

Methods and full results / 手法と全結果: https://github.com/zuizui0223/kiri/tree/analysis/v1.3-cloud-position-20261226/docs (`WINTERFINE_*`, `WINTER100_*`, `WINTERPLANT_*`, `COLDSEASON_*`, `NIGHT_*`, `PREDAWN_*`, `DRYDAY_*`, `KYUSHU2_*`, `EARTHENV_*`, `KYUSHU_PLAN`, `KYUSHU_ERROR`, `OPENLAND_*`, `LANDSAT57_PLAN`, `SYNOP_LOW_PLAN`, `SYNOP_LOW_RESULTS`, `MODIS250_PLAN`, `PM250_PLAN`, `HOLDOUT14_PLAN`, `GK2A_FIX`, `HOLDOUT12_*`, `COMPOSITE_PLAN`, `AFTERNOON_*`, `DAWN_*`, `STRIPE_*`, `DIURNAL_*`, `SLOPE_GK2A_*`, `SLOPE_V13_*`, `SLOPE_V12_FULL_*`, `SLOPE_VIIRS_*`, `PLANT_FOG_*`, `SLOPE_JAPAN_*`, `SLOPE_V1_*`, `FINE100_*`, `FINE_JAPAN_*`)

`validation_500m_cells.csv`: lat, lon = south-west corner of the 1° cell; n = pixels ≥ 200 m; r2 = share of variance explained by elevation; t1 = split-half correlation; t2, t2lo = correlation with Sentinel-2 and its lower 95% limit; t_h8_h9 = correlation between the Himawari-8 and Himawari-9 periods; ok = passed.

`validation_hourly_cells.csv`: t_halves = split-half correlation of the afternoon-minus-morning difference at equal elevation; t_himawari = correlation with Himawari V1.3, 15:00 minus 08:00; `_sun_removed` = after also removing the sun angle on the slope; r_sun = correlation with the sun angle; sd_equal_elevation = standard deviation (fraction); ok = passed.

`validation_total_estimate.csv`: errors of the total estimate by group of stations (no station values are included). `validation_100m_new_mountains.csv` and `validation_250m_early_afternoon_new_mountains.csv`: areas never used before; `a_` = differences within ~2.5 km, `b_` = differences within 500 m pixels, reliability = repeatability of the reference between odd and even years. `validation_100m_test_mountains.csv`: the 16 areas not used for training that decided on MODIS. `validation_500m_1030_new_mountains.csv`: correlation of each version with Landsat in the 12 new areas, by scale.

`validation_100m_kyushu.csv`: correlation within ~2.5 km of each map with VIIRS (November–April) and with Landsat, VIIRS and their mean (May–October), by mountain area of Kyushu. `validation_100m_nov_apr_new_mountains.csv`: correlation of each map with winter Landsat in the six areas not used for training, by reference (kiri's rule, CFMask) and scale; reliability = repeatability of the reference between odd and even winters.

`validation_nov_apr.csv`: errors of the winter total by group of stations, for the half-year and for single months; alternatives: the May–October total (or the winter half-year map) plus a national difference (simple), or plus differences interpolated from surrounding stations. `validation_nov_apr_cells.csv`: lat, lon = south-west corner of the 1° cell; n = pixels ≥ 200 m; the correlation of two halves of the dates and with EarthEnv November–April; passed = first ≥ 0.5 and second > 0.
