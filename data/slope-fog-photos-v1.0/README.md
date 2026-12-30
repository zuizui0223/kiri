# 写真から推定した山岳斜面の霧頻度 v1.0

国立公園のライブカメラの写真 **11,647枚**（2011〜2026年、10の斜面）から、斜面が雲や霧で見えない時刻を、**標高50 mごと**に読み取ったデータです。写真から判定したのは斜面の見え方です。視程1 km未満の霧の頻度は、写真の遮蔽率と観測局の視程記録から推定しました。地図の確かめ、標高ごとの霧の量の比較、モデルの学習に使えます。

*When was a mountain slope hidden in cloud? Read from 11,647 photographs of ten slopes in Japan (2011–2026) for every 50 m of elevation. [English notes](#english)*

![8つの斜面で、霧の中にある時刻の割合を標高ごとに示した図。写真の値とRealFog Japan v1.1の値を並べた。屋久島はRealFogが多く、烏ヶ山は少ない。](fog_by_elevation.png)

## ファイル

|ファイル|中身|
|---|---|
|`photographs.csv.gz`|写真1枚×標高50 m×左・中・右ごとの読み（367,752行）|
|`monthly.csv`|斜面×月×時刻×標高ごとの割合。写真の枚数、見えない割合、霧の割合、同じ時刻のRealFog Japan v1.1|
|`slopes.csv`|斜面の名前、向き、標高、カメラからの距離、期間、枚数、AI基準判読との一致率|
|`distance_ratio.csv`|「見えない」を「霧（視程1 km未満）」に直す比|
|`readings.csv`|AIによる基準判読の記録（660枚、判読不能を含む）|
|`realfog_v1_1_check.csv`|RealFog Japan v1.1との比較（9・12・15時）|

`photographs.csv.gz` の列：`slope` 斜面、`time_jst` 撮影時刻（日本時間）、`side` 写真の左・中・右、`elevation_m` 標高帯の真ん中、`distance_km` カメラからの距離、`hidden_probability` 見えない確率、`hidden` 0.5より大きければ1。

`readings.csv` の数字は、雲の下端の標高（m）です。0はその側の斜面が全部見えない、9999は全部見える、空欄は読めない写真です。

カメラの位置は入れていません。`slopes.csv` の `camera_page` から、環境省のページで見られます。

## 10の斜面

|斜面|標高（m）|期間|枚数|AI基準判読との一致|
|---|---|---|---:|---:|
|屋久島 太忠岳|1,100〜1,550|2024〜2026|924|97.9%|
|阿蘇 根子岳|700〜1,400（昔は1,000〜）|2011〜2014、2023〜2026|2,938|98.7%（昔96.3%）|
|霧島 韓国岳|1,300〜1,650|2023〜2026|1,265|98.9%|
|九重 三俣山|1,100〜1,750|2015〜2018|1,794|99.1%|
|大山 烏ヶ山|1,000〜1,400|2024〜2026、5〜10月|626|99.2%|
|大山 大山寺側|950〜1,700|2015〜2018、5〜10月|1,083|97.8%|
|蒜山三座|650〜1,200|2014〜2017、5〜10月|1,051|97.3%|
|穂高（上高地から）|2,000〜3,150|2023〜2025、5〜10月|833|95.9%|
|磐梯山（約6〜7 km先、参考）|1,150〜1,600|2024〜2026、5〜10月|495|95.5%|
|羅臼岳（約4〜9 km先、参考）|400〜1,600|2023〜2025、5〜10月|638|97.8%|

3日に1日、9・12・15時（5〜8月は6・18時も）。

**95.5〜99.2%は、画像モデルとAI（Claude）が斜面の見え方を同じように判定した区画の割合です。** 各カメラの画像を分類器の学習から外し、写真の左・中・右と標高帯を組み合わせた区画ごとに比較しました。判読不能の部分と雲の下端から上下25 m以内の区画を除いています。660枚のうち19枚は全区画が判読不能でした。この一致率から、視程1 km未満の霧の推定精度は分かりません。

## 使う前に知っておくこと

1. **基準の読みは、AI（Claude）が写真を1枚ずつ見て付けました。人による確かめは、まだです。** `readings.csv` に全部入れたので、写真と見比べて確かめられます。
2. **「見えない」は「霧」と同じではありません。** 斜面まで見通せないことを表し、強い雨やもやも入ります。霧の割合には `fog_percent` を使ってください。気象観測所の視程から決めた比を掛けて、視程1 km未満に直した推定値です。斜面が遠いほど、この直しは大きくなります（2 kmで約0.8倍、4 kmで約0.6倍）。
3. **表しているのは、写っている斜面だけです。** 約4 km離れた反対側の斜面までは参考になりましたが、8 km以上離れると当てはまりませんでした。
4. **夜はありません。** 冬（11〜4月）があるのは、屋久島・阿蘇・霧島・九重だけです。
5. 年が斜面ごとに違います。平年値ではありません。斜面どうしを比べる時は、同じ時刻のRealFogとの差で比べるほうが安全です。
6. 標高帯と左・中・右は、独立な標本ではありません。同じ写真の行は一緒に扱ってください（日や週の単位で再抽出する、など）。
7. 2011〜2013年の阿蘇は、各時刻の約1時間後（9時台なら9時59分）の写真です。

## RealFog Japan v1.1 と比べると

斜面まで近い8つの斜面では、時刻ごとの霧の見分け（AUC）は平均0.89、霧の割合のずれは平均6.2ポイントでした。屋久島の太忠岳では過大推定（上部で写真推定37%、RealFog 51%）、大山の烏ヶ山は少なすぎます（39%、24%）。

写真のない山でRealFogの値を使う時は、この8つの斜面のずれから、対数オッズで±0.40（約3分の2の幅）、±0.88（95%の幅）を付けることを勧めます。たとえば19%なら、14〜26%と9〜35%です。8つだけから決めた目安です。

## 作り方

1. カメラの向きと画角を、写真の稜線と10 mの標高データを合わせて決める。
2. 写真ごとに位置のずれを直し、斜面を標高50 m×左・中・右の区画に分ける。
3. 学習済みの画像モデル（DINOv2 ViT-S/14）の値を、同じカメラの晴れた写真と比べ、ロジスティック回帰で「見えない」確率にする。学習は8台のカメラ、確かめは1台ずつ抜いて行い、残り3台分（大山寺側、蒜山、昔の阿蘇）は学習に一度も使わずに確かめた。
4. 距離の補正の比は、九州の斜面は阿蘇山、ほかの斜面は阿蘇山・雲仙岳・日光の視程の記録から決めた。

記録：[写真の読み方](https://github.com/zuizui0223/kiri/blob/analysis/v1.3-cloud-position-20261226/docs/DEEPREAD_PLAN.md)、[RealFogとの比較](https://github.com/zuizui0223/kiri/blob/analysis/v1.3-cloud-position-20261226/docs/REALFOG14_RESULTS.md)、[表を作ったコード](https://github.com/zuizui0223/kiri/blob/analysis/v1.3-cloud-position-20261226/scripts/slopefog_pack.py)。`python check.py` で、`monthly.csv` を写真ごとの表から計算し直せます。

## 引用とライセンス

zuizui0223 (2026). *Mountain slope fog frequency estimated from photographs, Japan, v1.0: cloud on ten mountain slopes by elevation, 2011–2026.* https://github.com/zuizui0223/kiri

CC BY 4.0。使う時は [ATTRIBUTION.md](ATTRIBUTION.md) の出典を残してください。写真そのものは入っていません。

## English

Each row of `photographs.csv.gz` says whether a 50 m elevation band of a slope could be seen from a national-park live camera (`hidden` = 1: not seen). `fog_percent` in `monthly.csv` estimates the frequency of visibility below 1 km with the ratios of `distance_ratio.csv`, which come from visibility records at mountain weather stations.

- **The reference readings (660 photographs) were made by an AI (Claude) looking at each picture; no person has checked them yet.** With each camera held out, the classifier agreed with Claude on 95.5–99.2% of eligible image patches. This measures agreement on obscuration. It does not establish accuracy for fog with visibility below 1 km. Unreadable sectors and bands within 25 m of the cloud edge were excluded. All three sectors were unreadable in 19 of the 660 photographs.
- "Hidden" also includes heavy rain and haze. Mt. Bandai and Mt. Rausu are 4–9 km from the camera and are given for reference only.
- The data describe the slope in the picture. They did not transfer to slopes 8 km away or more.
- Daytime only (6–18 h, every third day). November–April only for Yakushima, Aso, Kirishima and Kuju. Years differ between slopes; these are not climate normals.
- Rows of one photograph are not independent samples.
