# Kiri RealFog Japan v1.2

> **正式公開：2026年12月30日。** [全国山地版 ZIP](https://github.com/zuizui0223/kiri/releases/download/realfog-japan-v1.2/realfog-japan-v1.2.zip) · [リリース](https://github.com/zuizui0223/kiri/releases/tag/realfog-japan-v1.2) · [v1.1（旧版）](https://github.com/zuizui0223/kiri/releases/tag/realfog-japan-v1.1)。

日本の**標高600 m以上の山地**で、地上の視程が1 km未満になる（その場所が雲や霧の中に入る）時刻の割合を推定した研究用データです。1991〜2020年、約500 m格子、月別・時刻別。

*Share of hours with visibility below 1 km on the mountains of Japan above 600 m, 1991–2020, 500 m grid, by month and by hour. Version 1.2 corrects Yakushima and eight photographed slopes. English notes at the end.*

## v1.1 からの変更

**変わったのは344,609画素のうち1,789画素（0.5%）です。ほかの値はv1.1とまったく同じです。**

1. **屋久島（標高600 m以上の943画素）の霧を減らしました。** v1.1は屋久島で霧を多く見積もっていました。元の気象データ（約25 km）では、屋久島がほとんど海として扱われるためです。気象庁の5 kmモデルの上空の湿度と、ひまわり9号の低い雲から計算し直しました。
2. **写真のある8つの斜面のまわりを、写真の値に合わせました。** 3 kmまで（5 kmで0）、写っている標高の範囲、9・12・15時だけです（屋久島、阿蘇、霧島、九重、大山の2斜面、蒜山、穂高）。

|屋久島の標高|v1.1（1年平均）|**v1.2**|雨のない霧 v1.1|v1.2|
|---|---:|---:|---:|---:|
|600〜900 m|24.0%|**12.7%**|14.2%|7.5%|
|900〜1,200 m|40.2|**21.6**|21.9|11.8|
|1,200〜1,500 m|47.9|**30.8**|26.3|16.9|
|1,500 m以上|52.1|**36.5**|28.5|20.0|

![屋久島の霧の1年平均。v1.1、v1.2、その差。](yakushima_v1.1_v1.2.png)

## ファイル

|ファイル|中身|
|---|---|
|`RealFog_Japan_v1.2_fog.tif`|すべての霧。バンド1＝5〜10月、2＝11〜4月、3＝年|
|`…_fog_by_month.tif`|1〜12月|
|`…_fog_by_hour_may-oct.tif`、`…_nov-apr.tif`|日本時間 0・3・6・9・12・15・18・21時|
|`…_fog_without_rain*.tif`|雨のない霧。上と同じ組み合わせ|
|**`…_method.tif`**（新しい）|**1＝v1.1のまま、2＝写真に合わせた、3＝屋久島の補正、4＝屋久島の補正と写真の両方**|
|`…_photo_weight.tif`（新しい）|写真に合わせた強さ（0〜1）。5〜10月、11〜4月|
|`…_fog_without_level.tif`|水準の補正をする前の霧（v1.1と同じ。屋久島の補正は入っていない）|
|`…_flag.tif`|1＝600〜2,000 m、2＝2,000 mより上（v1.1と同じ）|
|`scores_photographs.csv`、`validation_photographs.csv`|写真との比べ方の成績と、その元の表|

EPSG:4326、0.005度。生の値に0.0001を掛けると割合（0〜1）。頻度の欠測は65535、`flag`と`method`の欠測は0です。欠測は霧ゼロを意味しません。読み込み時に倍率が適用される場合は、もう一度掛けないでください。

## どこまで確かめたか

写真（国立公園のライブカメラ、9・12・15時）から推定した霧の割合とのずれ（ポイント）：

|確かめ方|v1.1|**v1.2**|
|---|---:|---:|
|年を1年ずつ抜く、8斜面の平均|7.2|**4.5**|
|　うち九州の4斜面|7.2|**4.3**|
|　うち屋久島|15.0|**5.9**|
|**カメラを丸ごと抜く、屋久島**（屋久島の写真を一度も使わない）|15.2|**5.1**|
|カメラを丸ごと抜く、大山 烏ヶ山／大山寺側|10.5／4.8|**8.3／3.7**|
|カメラを丸ごと抜く、ほかの5斜面|変わらない|変わらない|

- 屋久島の6時と18時（2026年5〜8月、写真19枚と14枚）でも、ずれは17.5→2.0、13.9→3.1でした。
- 日本の600 m以上の観測局10か所の画素の値は、v1.1と同じです。
- **同じ補正を九州本土の全体に使うと、雲仙岳と九重で悪くなったので、使っていません。**

## 今後の追加検証

正式公開時点で、火山カメラ（気象庁）の2026年12月26日以降の画像による霧島・阿蘇・九重の山頂の独立追加検証は未実施です。必要な気象データが揃い次第検証し、結果に応じて後続版で九州本土の写真補正の見直しを行います。公開済みのv1.2は固定します。

## 使ってよいこと・いけないこと

- **使える**：600 m以上で、山と山を比べる。月・季節の違いを比べる。
- **屋久島とほかの山を比べる時は、v1.1ではなくv1.2を使ってください。** 屋久島の中だけで場所を比べる時は、どちらでもほぼ同じです（場所どうしの相関0.96）。
- **屋久島で確かめたのは、東側の太忠岳の1つの斜面（約1,100〜1,550 m）だけです。** 西側、北側、1,550 mより上、夜（21・0・3時）は確かめていません。補正は2026年の1年から決めました。
- **朝と午後の比較は、`photo_weight`が1に近い所だけにしてください。** 写真のない所では、午後の霧の増え方が弱いままです（屋久島の5〜10月の9時→15時は、写真+18ポイント、写真に合わせる前の補正+7ポイント）。
- **写真に合わせた境目（3〜5 km）をまたいで、近い地点どうしを比べない**でください。`method` で確かめられます。
- **使えない**：1つの山の中の、同じ高さの斜面の違い。近い地点どうしの植物の比較。霧と標高は強く重なるので、標高を一緒に入れて、結論が変わらないかを確かめてください。
- 雪の多い山の11〜4月は、確かめた局がありません。
- 霧の水の量、続く長さ、葉のぬれ、道路の見通しの判断には使えません。

写真の霧の割合は、斜面の見えない割合を観測局の視程記録で直した推定値です。**写真の基準の読みはAI（Claude）が行い、人による確認はまだです。** v1.1からの作り方と、ほかの確かめは [v1.1の説明](https://github.com/zuizui0223/kiri/blob/main/release/realfog-japan-v1.1/README.md) を見てください。

## 作り方（v1.2で足した部分）

- **屋久島**：斜面の写真（阿蘇、霧島、烏ヶ山、磐梯山。屋久島は入れない）で、斜面が見えない確率の式を決めました。材料は、気象庁MSMの斜面の標高と上下の湿度・上昇流・凝結高度・雨・風と、9・12・15時はひまわり9号の明るさと雲頂です。2025年12月10日〜2026年11月30日について、この式とv1.1の値の差（対数オッズ）を画素・半年・時刻ごとに出し、約2.5 km・標高100 mの幅でならして、1991〜2020年のv1.1に足しました。
- **写真の斜面**：[写真から推定した斜面の霧 v1.0](https://github.com/zuizui0223/kiri/tree/main/data/slope-fog-photos-v1.0) の写真で、半年・時刻・標高ごとの差を決めました。月ごとと季節の値には、時刻の平均の変化を入れました。
- 雨のない霧は、すべての霧に対する割合をv1.1のまま保ちました。
- 手順と結果の全記録：枝 [`analysis/v1.3-cloud-position-20261226`](https://github.com/zuizui0223/kiri/tree/analysis/v1.3-cloud-position-20261226/docs) の REALFOG17〜23、rf12rc1。

## 引用とライセンス

zuizui0223 (2026). *Kiri RealFog Japan v1.2: share of hours in fog on the mountains of Japan, 1991–2020.* CC BY 4.0。再配布には `ATTRIBUTION.md` の出典を保ってください。

## English notes

**Released on 30 December 2026.** The independent additional volcano-camera validation (from 26 December 2026) was not yet completed at release; any resulting changes will be made in a subsequent version. Only 1,789 of 344,609 cells differ from v1.1. (1) Fog on Yakushima (943 cells above 600 m) is lowered: the 25 km reanalysis behind v1.1 treats the island mostly as sea. The correction comes from the upper-air humidity of the 5 km JMA model and low cloud seen by Himawari-9 in one year (December 2025 to November 2026), with a formula that never saw a photograph of Yakushima; at the photographed slope the mean difference falls from 15.2 to 5.1 points. (2) Cells within 3 km (fading to 5 km) of eight photographed slopes are fitted to the photographs at 9, 12 and 15 h. With each year left out, the mean difference over the eight slopes falls from 7.2 to 4.5 points. Use `method` and `photo_weight` to see where values changed. On Yakushima only one eastern slope (about 1,100–1,550 m) was checked, and no night hours. The reference reading of the photographs was made by an AI model (Claude) and has not been checked by a person. For limits that are unchanged from v1.1, see its README.
