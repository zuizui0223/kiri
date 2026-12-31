# Kiri | 日本の山地の低層雲と霧

## RealFog Japan v1.2

[**山地の霧データ一式（ZIP・36 MB）**](https://github.com/zuizui0223/kiri/releases/download/realfog-japan-v1.2/realfog-japan-v1.2.zip) · [地図と使い方](https://github.com/zuizui0223/kiri/blob/realfog-japan-v1.2/release/realfog-japan-v1.2/README.md) · [正式リリース](https://github.com/zuizui0223/kiri/releases/tag/realfog-japan-v1.2) · [引用情報](https://github.com/zuizui0223/kiri/blob/realfog-japan-v1.2/release/realfog-japan-v1.2/CITATION.cff) · [v1.1（旧版）](https://github.com/zuizui0223/kiri/releases/tag/realfog-japan-v1.1)

**標高600 m以上**の山地で視程1 km未満の霧が発生する頻度を推定しました。1991〜2020年、約500 m格子、12か月・季節別8時刻。雨のない霧も別に収録しています。夕方18時は時刻別ファイルの第7バンドです。

[Ground fog and fog without rain in Japan, ≥600 m, 1991–2020](https://github.com/zuizui0223/kiri/releases/tag/realfog-japan-v1.2)

**v1.2（2026年12月30日正式公開）**：屋久島と写真観測8斜面の補正を追加しました。全国344,609画素中1,789画素（0.5%）を更新し、その他はv1.1と同じです。補正範囲と強度を示す `method`・`photo_weight` も同梱しています。

| 写真との平均誤差（ポイント） | v1.1 | v1.2 |
|---|---:|---:|
| 8斜面（年を除外） | 7.2 | **4.5** |
| 九州4斜面（年を除外） | 7.2 | **4.3** |
| 屋久島（カメラを除外） | 15.2 | **5.1** |

屋久島と他の山域の比較ではv1.2を使用してください。屋久島の北・西側、高標高部（1,550 m以上）、夜間は未検証です。朝と午後の比較は `photo_weight` が1に近い範囲に限ってください。火山カメラの2026年12月26日以降の画像による霧島・阿蘇・九重の独立追加検証は公開時点で未実施です。[詳しい検証範囲と利用上の注意](https://github.com/zuizui0223/kiri/blob/realfog-japan-v1.2/release/realfog-japan-v1.2/README.md)

**2026年12月31日追記 — 追加検証結果：** 立山で不合格となった本州高山の一律補正は開発候補だけに含まれており、正式公開済みv1.2には入っていません。公開ZIPは変更しません。本州1,700 m以上、屋久島1,600 m超、写真のない九州の山域、1991〜2020年への時間外移転には不確かさが残ります。阿蘇の追加補正と11斜面を組み合わせた第27段の別候補（v1.1から5,019画素変更）は次期版v1.2.1の開発候補として区別し、公開前に独立追加検証を行います。[追加検証と利用上の注意（2026-12-31）](docs/REALFOG_V12_ADVISORY_20261231.md)

> [!WARNING]
> **標高600 m未満ではRealFog Japan v1.0を使用しないでください。** 標高200 m未満の180局で、霧の頻度は実測0.48%に対して補正後2.97%、補正前も1.47%でした。低地の過大推定は補正を外しても残ります。欠測は霧ゼロを意味しません。
>
> **Do not use RealFog Japan v1.0 below 600 m.** Both corrected and uncorrected estimates overstate lowland fog frequency.

## 写真から推定した山岳斜面の霧頻度 v1.0（新しいデータ）

[**データと説明**](data/slope-fog-photos-v1.0/README.md) · [写真ごとの表（CSV・1.5 MB）](https://github.com/zuizui0223/kiri/raw/main/data/slope-fog-photos-v1.0/photographs.csv.gz) · [月・時刻・標高ごとの表（CSV）](https://github.com/zuizui0223/kiri/raw/main/data/slope-fog-photos-v1.0/monthly.csv)

国立公園のライブカメラの写真11,647枚から、**10の斜面が雲や霧で見えない時刻を標高50 mごとに**読み取ったデータです（屋久島、阿蘇、霧島、九重、大山の2斜面、蒜山、穂高、参考として磐梯山と羅臼岳。2011〜2026年、日中）。地図の確かめや、標高ごとの霧の量の比較に使えます。視程1 km未満の霧頻度は、写真の遮蔽率を観測局の視程記録で補正した推定値です。基準の読みはAI（Claude）によるもので、人による確認はまだです。

*Fog frequency estimated from 11,647 photographs of ten mountain slopes in Japan, for every 50 m of elevation.*

![8つの斜面で、霧の中にある時刻の割合を標高ごとに示した図。写真の値とRealFog Japan v1.1の値を並べた。](data/slope-fog-photos-v1.0/fog_by_elevation.png)

## kiri slope cloud V2.2

日本の山地斜面に**低い雲がかかる頻度**を、衛星画像から推定したデータです（昼は一年を通して、夜は5〜10月。500 m・250 m・100 m。昼は夏も冬も100 m）。雲が地面に接しているかは判定できません。**地表霧の発生率や霧日数には換算できません。** 九州の13の山を監視カメラの画像で確かめると、「低い雲」と判定した時に山頂が実際に雲の中だったのは約3分の2でした（2026年12月の8日間、[予備の結果](https://github.com/zuizui0223/kiri/blob/analysis/v1.3-cloud-position-20261226/docs/CAMERA_RESULTS.md)）。残りの時は、山頂が見えていました。

[**V2.2 データ一式をダウンロード（ZIP・約516 MB）**](https://github.com/zuizui0223/kiri/releases/download/slope-cloud-v2.2/slope-cloud-v2.2.zip) · [公開ページ](https://github.com/zuizui0223/kiri/releases/tag/slope-cloud-v2.2) · [V2.2の説明](https://github.com/zuizui0223/kiri/blob/slope-cloud-v2.2/release/slope-cloud-v2.2/README.md) · [全レイヤーと検証結果 / Full guide（V2.1まで）](https://github.com/zuizui0223/kiri/blob/slope-cloud-v2.1/release/slope-cloud-v2.1/README.md)

> **古い版を使った方へ**：V1.3.1の1時間ごとの層（海岸と残雪のある高山）と、V1.8の「朝と昼すぎの総量」（水準が平均0.5ポイント低い）には誤りがありました。どちらも直してあるので、V2.2に差し替えてください。
>
> **Corrections:** the hourly file of V1.3.1 (coasts, late snow) and the morning and early-afternoon totals of V1.8 (level 0.5 points too low) were wrong. Both are corrected; please use V2.2.

**Low-cloud frequency on mountain slopes in Japan**, by day through the year and at night from May to October. These maps show low clouds seen from space. They cannot establish whether clouds touched the ground: on 13 mountains of Kyushu, cameras showed the summit inside the cloud in about two thirds of the low-cloud cases (8 days in December 2026, preliminary). [English guide](https://github.com/zuizui0223/kiri/blob/slope-cloud-v2.1/release/slope-cloud-v2.1/README.md#english) · [Python](https://github.com/zuizui0223/kiri/blob/slope-cloud-v2.2/release/slope-cloud-v2.2/example.py) · [R](https://github.com/zuizui0223/kiri/blob/slope-cloud-v2.2/release/slope-cloud-v2.2/example.R)

![九州の昼の低い雲の総量の推定を、5〜10月と11〜4月で並べた100 mの地図。夏は九州山地や大隅半島の山に多く、冬は北西側の山と屋久島に多い。](docs/v21/kyushu_100m_summer_winter.png)

九州の低い雲の総量の推定（昼、100 m）。夏は山地全体に、冬は北西側の山と屋久島に多くなります。

## 研究目的に合わせた選び方

| 調べたいこと | 最初に使うデータ | 確認すること |
|---|---|---|
| 離れた山どうし・全国での、雲の量と生物の分布の関係 | **総量の推定** `kiri_slope_cloud_500m_total_estimate.tif`（5〜10月） | `warm_corrected` に替えて結論が変わるか。標高と雲の関係を調べるのには使わない（標高の傾きの一部は式が入れたもの） |
| **冬の雲**（常緑の植物の冬の日当たりや乾き、落葉期） | `kiri_slope_cloud_500m_nov_apr_day.tif`（11〜4月） | 雪の多い所は値なし（九州はほぼ全域にあり）。夏とは模様が違うので、別の変数として扱う |
| 梅雨・盛夏・秋・冬など、月ごとの雲 | `kiri_slope_cloud_500m_total_by_month.tif`（5〜10月）と `kiri_slope_cloud_500m_nov_apr_day_by_month.tif`（11〜4月） | 月で変わるのは、約8〜16 kmより大きな模様と量だけ |
| **夜の雲**（葉のぬれ、夜の冷え込み） | `kiri_slope_cloud_500m_night.tif`（5〜10月、1時40分ごろ） | 夜は盆地や谷に多く、昼とは模様が違う。冬の夜の層はない |
| 同じ標高でも雲のかかりやすい場所 | `equal_elevation_difference` のファイル（夏の昼、冬の昼、夏の夜、100 m、250 m） | 正の値は、周辺の同じ標高の地点より高頻度。地形や気候の影響は残ります |
| 朝と昼すぎの違い | `kiri_slope_cloud_500m_total_morning_afternoon.tif`、1時間ごとの層 `kiri_slope_cloud_hourly_500m.tif` | 5〜10月。雲の量と一緒に使います |
| **1つの山の中の細かな差** | `kiri_slope_cloud_100m_japan_may_oct.tif`（5〜10月）と `kiri_slope_cloud_100m_japan_nov_apr.tif`（11〜4月） | 昼の平均。夏と冬が同じ格子なので、そのまま比べられる。推定値。**夏は低地の一部（東京・千葉、伊勢湾の沿岸、釧路〜根室の海岸など）に値がなく、冬は北海道・東北・日本海側のほとんどに値がない**（500 m版を使う） |
| 朝10時30分、昼すぎ（13時ごろ）の細かな差 | 100 m版（朝）、250 m版（昼すぎ） | 5〜10月。地形・Sentinel-2・MODISを使った推定値 |
| 調査地点の値をまとめて読む | [`kiri_points.py`](https://github.com/zuizui0223/kiri/blob/slope-cloud-v2.2/release/slope-cloud-v2.2/kiri_points.py)、[`kiri_points.R`](https://github.com/zuizui0223/kiri/blob/slope-cloud-v2.2/release/slope-cloud-v2.2/kiri_points.R) | 緯度経度の表を渡すと、すべての層の値と注意を付けて返します。手元で動くので、位置は外に出ません |
| 山地の地表霧の頻度 | [RealFog Japan v1.2](https://github.com/zuizui0223/kiri/releases/tag/realfog-japan-v1.2) | 600 m以上に限定。山域間や季節の比較に使用。屋久島を補正済み。朝と午後の比較はphoto_weightが1に近い範囲に限る |
| **1つの斜面の、標高ごとの霧**（写真からの推定値） | [写真から推定した山岳斜面の霧頻度 v1.0](data/slope-fog-photos-v1.0/README.md) | 10の斜面だけ、日中だけ。写っている斜面の外へは広げない |
| 霧水の供給量 | 現地の霧水観測 | 低層雲や霧の頻度だけでは推定できません |

昼の層は2020年8月〜2022年11月と2023年8月〜2026年11月、夜の層は2023〜2026年です。観測年数は月によって異なるため、長期平年値としては使えません。

## 地図を解析する前に

1. ZIPを展開し、同じフォルダで `example.R` または `example.py` を実行します。GeoTIFFはEPSG:4326です。頻度と差の生値には0.0001を掛けます。Rのterraは自動換算するため、二重に掛けないでください。
2. 品質ファイルの第1層で、まず検証合格区画（値1）に絞ります（夏の昼、冬の昼、夜で別のファイルです）。合格は1度区画単位で、画素ごとの正確さを保証するものではありません。
3. 単一画素だけでなく、周囲の数画素の平均でも結果を比較します。九州で確認した500 m版の実効的な細かさは約2.5 kmです。
4. 上層雲で「隠れた」時刻を、晴れと同じに扱わないでください。地上の日照は、低い雲の時刻と同じくらい少なくなっています。

**検証の範囲**（くわしくは [全レイヤーと検証結果](https://github.com/zuizui0223/kiri/blob/slope-cloud-v2.1/release/slope-cloud-v2.1/README.md)、[全国の100 m版](https://github.com/zuizui0223/kiri/tree/slope-cloud-v2.2/docs/japan-v21)）

| 層 | 確かめた相手 | 結果 |
|---|---|---|
| 総量の推定（5〜10月の昼） | 気象台の目視の下層雲量、144地点（40 km以内の地点を抜いて予測） | 誤差2.2ポイント。九州22地点2.1、標高400 m以上の12地点2.1 |
| **総量の推定（11〜4月の昼）** | 同じ目視、雪の少ない88地点 | 誤差2.2ポイント（夏の地図を流用すると6.0）。九州22地点2.2。標高400 m以上の5地点では3.6 |
| **総量の推定（11〜4月の昼、九州）** | 日照時間の平年値1991〜2020年、95地点（地図作りに不使用） | 場所の違いの予測誤差が3.3から1.5ポイントに。1月の地点間の相関 −0.95 |
| 総量の推定（5〜10月の夜） | 気象台の目視（3時）、76地点 | 誤差3.1ポイント（昼の総量に全国共通の差を足すと4.4）。九州8地点2.5 |
| 夜の「同じ標高での差」 | 月明かりの画像（別の原理、同じ晩） | 相関の平均0.60、74区画すべてで正 |
| 100 m版（10時30分） | Landsat、一度も使っていない14山域 | まわり約2.5 kmとの差の相関0.43（標高だけなら0.31）。Landsatの雑音を補正すると0.87 |
| **九州の冬の100 m版** | 冬のLandsat、学習に使っていない6山域 | 同じく、雑音を補正した相関が0.62（500 m版）から0.87に。別の衛星・別の時刻（VIIRS、13時半）でも九州15山域すべてで500 m版より良い |
| **全国の100 m版**（夏と冬） | Landsatと、Terraの雲頂の気圧、開発に使っていない山域 | 周囲2.5 kmとの差の順位相関が、500 m版より夏は0.22→0.29（15山域すべてで改善）、冬は0.15→0.23（12山域のうち10で改善） |
| 250 m版（13時ごろ） | VIIRS、同じ14山域 | 同じく0.59（標高だけなら0.40）。雑音を補正すると0.87 |
| 12時・15時（500 m版） | VIIRS（13時30分ごろ、1,615場面） | 「同じ標高での差」の相関の平均0.79、72区画すべてで同じ向き |
| 1時間ごとの層 | 気象台など149地点の日照計（5〜8月、ほとんどが平地） | 「晴れ」の時の日照は晴天の91〜93%、「低い雲」の時は29〜37% |
| 低い雲と空気の乾き | 標高400 m以上の湿度計102地点 | 標高・位置だけの予測に低い雲を足すと、雨のない昼の飽差の予測誤差が約3割小さくなる。低地中心の九州99地点では確かめられない |

気象台や空港の多くは低地にあります。標高1,946 mより上に、量を確かめた地点はありません。

**細かい地図を使える土地**　森林が全くない広い草原・農地と、標高2,500 m以上の岩場・草地は、直接は確かめていません。100 m版ではなく500 m版を使ってください。

## Slope Cloud のバージョンと引用

解析にはV2.2のZIPを使用してください。V1・V1.1には最大数百 mの位置ずれ、V1.2には10時30分の雲の北への約500 mのずれ、V1.3には8時と15時の約2 kmごとの縞、V1.3.1には1時間ごとの層の誤り、V1.8には朝と昼すぎの総量の水準のずれがあります。総量の推定はV1.7で地域に合わせ、V1.9で夜、V2.0で冬半年、V2.1で九州の昼の100 m版（夏と冬）、V2.2でその範囲を全国に広げました。V1.4は公開していません（改善が確かめられなかったため）。GitHubの Source code にはデータ本体が含まれません。

> zuizui0223 (2026). *kiri slope cloud V2.2: low-cloud frequency on the mountain slopes of Japan by day through the year and at night from May to October (500 m, 250 m and 100 m).* [GitHub Releases](https://github.com/zuizui0223/kiri/releases/tag/slope-cloud-v2.2).

データはCC BY 4.0です。再配布時には[原データの出典と利用条件](https://github.com/zuizui0223/kiri/blob/slope-cloud-v2.2/release/slope-cloud-v2.2/ATTRIBUTION.md)を保持してください。[引用情報](CITATION.cff) · [解析方法](https://github.com/zuizui0223/kiri/tree/slope-cloud-v2.2/docs)
