# Kiri RealFog Japan v1.1

日本の**標高600 m以上の山地**で、地上の視程が1 km未満になる（その場所が雲や霧の中に入る）時刻の割合を推定した研究用データです。1991〜2020年、約500 m格子、月別・時刻別。昼の低い雲を扱う Slope Cloud V2.2 とは別の製品です。

*Share of hours with visibility below 1 km on the mountains of Japan above 600 m, 1991–2020, 500 m grid, by month and by hour, with a separate estimate for fog without rain. English notes at the end.*

## v1.0 からの変更（v1.0 を使った方へ）

- **v1.0 は低地で霧を多く見積もっています。** 補正前から低地で過大推定があり、山頂に合わせた一律補正でさらに増えました。日本の観測局と比べると、標高200 m未満の180局では実測0.5%に対し3.0%、200〜600 mの8局では0.5%に対し2.3%でした。
- v1.1 は、補正を標高400 mから1,000 mにかけて少しずつ強くします。600 m以上の9局では、ずれの平均が2.6→1.7ポイントになります。
- **600 m未満は値を入れていません。** 場所による霧の多い少ないを当てられないことが分かったためです。
- 月別、0時・6時、「雨のない霧」を加えました。標本は1季節1時刻あたり90日から約360日に増えました。

## ファイル

|ファイル|中身|
|---|---|
|`RealFog_Japan_v1.1_fog.tif`|すべての霧。バンド1＝5〜10月、2＝11〜4月、3＝年|
|`RealFog_Japan_v1.1_fog_by_month.tif`|1〜12月|
|`RealFog_Japan_v1.1_fog_by_hour_may-oct.tif`、`…_nov-apr.tif`|日本時間 0・3・6・9・12・15・18・21時|
|`RealFog_Japan_v1.1_fog_without_rain*.tif`|雨のない霧。上と同じ組み合わせ|
|`RealFog_Japan_v1.1_fog_without_level.tif`|水準の補正をする前の霧（5〜10月、11〜4月）|
|`RealFog_Japan_v1.1_flag.tif`|1＝600〜2,000 m（日本の観測で確かめた）、2＝2,000 mより上（中国・台湾の山だけで確かめた）|

EPSG:4326、0.005度。生の値に0.0001を掛けると割合（0〜1）。頻度の欠測は65535、flagの欠測は0です。読み込み時に倍率が適用される場合は再度掛けないでください。使い方は `example.py`、`example.R`。

## どこまで確かめたか

|確かめ|結果|
|---|---|
|式が一度も見ていない11の霧の山（伊吹山、剣山、韓国、中国。補正の前）|山ごとの割合の相関0.93、ずれ6.0ポイント、時刻ごとの見分け AUC 0.90|
|学習に使っていない時刻（0・6・18時）|相関0.92、ずれ5.7ポイント、AUC 0.89|
|日本の600 m以上の9局（地図の値と直接比べる）|相関0.99、ずれ1.7ポイント。v1.0と共通の6時刻で集計すると平均絶対誤差は2.58から1.77ポイントに減りました。**このうち6局は補正の値を決めるのに使ったので、独立ではない**|
|雨のない霧（同じ11の山）|相関0.87、ずれ3.7ポイント、AUC 0.82|
|標本の日による誤差|月の値0.5ポイント、季節の値0.3ポイント、季節×時刻の値0.7ポイント|

九州の火山カメラの新しい日の画像での確かめは、まだ終わっていません。

## 使ってよいこと・いけないこと

- **使える**：600 m以上で、山と山を比べる。月・季節・時刻の違いを比べる。「雨のない霧」を、降水量とは別の湿りの変数として使う。
- **使えない**：1つの山の中の、同じ高さの斜面の違い（九州の山では、標高との順位相関が0.90〜0.97で、標高とほぼ同じ情報）。近い地点どうしの植物の比較。
- **注意**：霧と標高は強く重なる。標高を一緒に入れ、結論が変わらないかを確かめる。補正の前後（`fog_without_level`）でも確かめる。
- 盆地の霧（日光、軽井沢などの盆地の一部、600 m未満の盆地）は、少なく出るか、月の形が合わない（軽井沢の月の相関0.31）。
- 雪の多い山の11〜4月は、雪の時刻を除いて学習しており、確かめた局がない。屋久島の山頂部（約50%）も、確かめる観測がない。
- 霧の水の量、続く長さ、葉のぬれ、道路の見通しの判断には使えない。

## 作り方

東アジアの63の観測局の視程（NOAA ISD、台湾の中央気象署）を正解に、ERA5 の気温・湿度・雲・風と、90 m の標高データから、時刻ごとの確率を4つの式の平均で出します。雪の時刻は除きます。日本の山で少なめに出るので、確率の対数オッズに、標高400 mで0、1,000 m以上で0.755になる値を足します。「雨のない霧」は別の式で、すべての霧を超えないように上限をかけます。衛星の画像は使っていません。解析の全記録は、枝 `analysis/v1.3-cloud-position-20261226` の `docs/REALFOG_*`〜`REALFOG6_*` にあります。

## 引用とライセンス

zuizui0223 (2026). *Kiri RealFog Japan v1.1: share of hours in fog on the mountains of Japan, 1991–2020.* データは CC BY 4.0。再配布には `ATTRIBUTION.md` の出典を保ってください。

## English notes

Values are the share of hours (stored as integers, multiply by 0.0001) with visibility below 1 km. **Version 1.0 overstated fog in the lowlands** (180 stations below 200 m: 0.5% observed, 3.0% on the map), with a positive bias already present before applying the mountain offset. Version 1.1 raises the offset gradually between 400 and 1,000 m and gives no value below 600 m, where the model has no skill between places. The unadjusted model was tested at 11 foggy mountains it had never seen (r = 0.93, mean difference 6.0 points). Use it to compare mountains, months and hours. Do not use it for slopes of the same height within one mountain: there it carries almost the same information as elevation. Winter values on snowy mountains and the top of Yakushima have not been checked.
