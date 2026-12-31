# Kiri RealFog Japan 次期版（v1.2.1 開発候補・第27段）

> **正式公開済みの [v1.2](https://github.com/zuizui0223/kiri/releases/tag/realfog-japan-v1.2) とは別の未公開候補です。** 正式版は1,789画素変更、第27段候補は5,019画素変更（いずれもv1.1比）。棄却された本州高山一律補正は正式版には含まれていません。以下の暫定ファイル名・図・表の「v1.2」は第27段の開発候補を指します。正式版と混同しないでください。2027年1月の独立追加検証後に別タグへの公開を判断します。[公開版との区別・追加検証](https://github.com/zuizui0223/kiri/blob/main/docs/REALFOG_V12_ADVISORY_20261231.md)。実行52771577772のZIPは文書が旧案のため、次期公開用には再構築します。

日本の**標高600 m以上の山地**で、地上の視程が1 km未満になる（その場所が雲や霧の中に入る）時刻の割合を推定した研究用データです。1991〜2020年、約500 m格子、月別・時刻別。

*Share of hours with visibility below 1 km on the mountains of Japan above 600 m, 1991–2020, 500 m grid, by month and by hour. Version 1.2 is assembled mountain by mountain. English notes at the end.*

## v1.1 からの変更：山ごとにパズルのように組み立てた

1つの式を全国に当てると、合う山と合わない山が出ます。v1.2は、山のまとまりごとに、写真や観測局で一番よく合った方法を入れました。**344,609画素のうち5,019画素（1.5%）が変わり、残りはv1.1と同じ値です。変わった所の多くは九州（屋久島と阿蘇）です。** どこに何を使ったかは `method` で分かります。

|ピース（`method`）|直し方|画素|証拠|
|---|---|---:|---|
|**屋久島（3）**|気象庁5 kmモデルの上空の湿度と、ひまわり9号の低い雲から計算し直した。島全体・全部の時刻|943|屋久島の写真を使わずに作り、写真で確かめた|
|**阿蘇（7）**|v1.1と新しい式の真ん中。9・12・15時|3,309|4年とも同じ方法が選ばれた。選ぶのに使っていない2011〜14年の写真でも、ずれが5.1→4.5ポイントに減った|
|**写真のある斜面（2、または+1）**|写真の値に合わせた。3 kmまで（5 kmで0）、写っている標高、9・12・15時|1,137|11の斜面、年を抜いて確かめた|
|霧島、九重、雲仙、本州の高い山、ほかの山（1）|v1.1のまま|339,587|霧島・九重・雲仙は、どの直し方よりv1.1が合った。**本州の高い山は、直し方が確かめに落ちた**（下）。ほかは証拠がない|

![九州と本州中部で、v1.2の霧、v1.1との差、使ったピースを示した地図。](pieces_v1.2.png)

## どこまで正しいか

写真（国立公園のライブカメラ、9・12・15時、11の斜面）から推定した霧の割合とのずれの平均（ポイント）：

|確かめ方|v1.1|**v1.2**|
|---|---:|---:|
|年を1年ずつ抜く、11斜面|7.8|**5.1**|
|カメラを丸ごと抜く（＝写真のない場所）、11斜面|7.4|**6.1**|
|　うち九州の4斜面|6.7|**4.0**|
|　うち屋久島|15.2|**5.1**|

- **良くなったのは、九州と、写真のある斜面です。** 写真のない本州・四国の山は、v1.1と同じ正しさです。
- **作るのに使っていない3つの山**での、同じ時刻のv1.1のずれは、火打山7.6、燧ヶ岳7.8（どちらも多すぎ）、立山1.0ポイントでした。時刻ごとの見分け（AUC）は0.91、0.90、0.89です。
- **本州の高い山（1,700 m以上）は、多すぎる山と合う山があります。** 穂高・火打山・燧ヶ岳では0.5（対数オッズ）ほど多すぎ、立山では合いました。前の候補では一律に下げていましたが、立山での確かめに落ちたので外しました。使う時は、値を0〜0.5下げても結論が変わらないかを見てください。
- 600 m以上の観測局8か所では、相関0.99、ずれ2.8ポイント（6局はv1.1の水準を決めるのに使用）。
- **屋久島の直しは2026年の1年から決めました。** 写真も衛星も使わない別の証拠（2000年10〜12月の公表された湿度の記録）とは矛盾しません。

### 研究での使い方ごとに

|比べ方|使えるか|根拠|
|---|---|---|
|**離れた山どうしの、霧の多い少ない**|**使える（下の幅を付けて）**|10斜面と8局で相関0.97、ずれ4.1（場所の間のばらつき14.5）。斜面だけなら相関0.86、ずれ4.9（ばらつき8.3）|
|**標高をそろえた、山どうしの違い**|**使える（同上）**|標高の影響を除いても相関0.94（斜面だけで0.86）。標高だけの予測のずれ12.5に対し、地図は4.1|
|**1つの山の中の、標高による違い**|**使える**|帯ごとの相関0.93〜0.99。ただし地図の増え方は、写真より弱い山が多い|
|月どうしの違い|**注意**|観測局では相関0.74〜0.97（軽井沢0.31）。斜面の写真では、10のうち4つしか合わない（0.6以上）|
|朝と午後の違い|**写真に合わせた所だけ**（`photo_weight`が1に近い）|ほかの所では、変化の向きや大きさが合わない山がある|
|夏と冬の違い|**注意**|冬の本州は、写真でも局でも確かめていない|
|同じ山・同じ標高の、近い斜面どうしの違い|**使えない**|どちらが多いかを当てる割合は53%で、偶然と変わらない|
|ある年・ある日の霧|**使えない**|30年の平均だけのデータ|

### 値の幅

写真のない山の値には、**山ごとの癖**による幅があります。対数オッズで±0.34（約3分の2）、±0.74（95%）です。1つの山を抜いて確かめると、9つの山のうち6つが内側の幅に、9つ全部が外側の幅に入りました。

|地図の値|約3分の2の幅|95%の幅|
|---:|---|---|
|10%|7〜13%|5〜19%|
|20%|15〜26%|11〜34%|
|40%|32〜48%|24〜58%|

同じ山の中の画素は、まとめて上か下に動くと考えてください（画素ごとに独立な誤差ではありません）。`example.py` に計算があります。

## 研究で使う時の手順（種の分布モデルなど）

1. **標高（または気温）を必ず一緒に入れ**、霧を足して予測が良くなるかを見る。
2. 1つの山で決まった結論にしない。**山を単位に抜く**交差検証をする（画素や地点の無作為な分割は、誤差を小さく見せる）。
3. 上の幅の上端と下端でも同じ結論になるかを確かめる。
4. `method` が違う場所の境目（写真の斜面の3〜5 km、阿蘇の15〜20 km）をまたいで、近い地点どうしを比べない。
5. 雨を除いた霧（`fog_without_rain`）でも確かめる。

## ファイル

|ファイル|中身|
|---|---|
|`RealFog_Japan_v1.2_fog.tif`|すべての霧。バンド1＝5〜10月、2＝11〜4月、3＝年|
|`…_fog_by_month.tif`|1〜12月|
|`…_fog_by_hour_may-oct.tif`、`…_nov-apr.tif`|日本時間 0・3・6・9・12・15・18・21時|
|`…_fog_without_rain*.tif`|雨のない霧。上と同じ組み合わせ|
|**`…_method.tif`**（新しい）|1＝v1.1のまま、2＝写真に合わせた、3＝屋久島、7＝阿蘇。4・8は、それぞれに写真の補正も入れた所（5・6は欠番）|
|`…_photo_weight.tif`（新しい）|写真に合わせた強さ（0〜1）。5〜10月、11〜4月|
|`…_fog_without_level.tif`、`…_flag.tif`|v1.1と同じ（v1.2の直しは入っていない）。flagは1＝600〜2,000 m、2＝2,000 mより上|
|`scores_photographs.csv`、`validation_photographs.csv`|写真との比べ方の成績と、その元の表|

EPSG:4326、0.005度。生の値に0.0001を掛けると割合（0〜1）。頻度の欠測は65535、`flag`と`method`の欠測は0です。欠測は霧ゼロを意味しません。読み込み時に倍率が適用される場合は、もう一度掛けないでください。

## まだ分からないこと

- **夜**は、どの山でも写真で確かめていません。
- **冬（11〜4月）の本州**は、写真でも局でも確かめていません。
- 屋久島で確かめたのは、東側の太忠岳の1つの斜面（約1,100〜1,550 m）だけです。補正は2026年の1年から決めました。
- **屋久島の1,600 mより上（36画素）は、多すぎる可能性があります。** 写真がありません。2000年10〜12月の公表された湿度の記録（江口、2003年度日本地理学会秋季大会、KAKEN 12680090）では、霧の多い帯は山頂まで続かず、1,800 mは海岸に近い湿度まで乾きました。この記録から決まる霧の上限（約39〜51%）に対し、同じ3か月の計算値はv1.1が57%、v1.2が42%です。
- 九州で写真のない山（九州山地、祖母・傾、大隅、脊振、多良、英彦山など）はv1.1のままです。作り方の違う2つの地図は、九州山地・祖母・傾の1,000 m以上で1〜3ポイント差、600〜1,000 mで2〜4ポイント差です。大隅の1,000 m以上（10画素）は36%対27%で9ポイント差があります。モデル間の一致は独立した精度検証ではないため、補正は広げません。
- **直しは、おもに2023〜26年の写真で決めました。** 阿蘇の同じ斜面では、写真とv1.1の差が、2011〜14年と2023〜26年で0.27（対数オッズ）違いました。1991〜2020年の平年値には、この分の幅も残ります。
- 南アルプスと富士山は、写真で確かめていません。
- 写真の霧の割合は、斜面の見えない割合を観測局の視程記録で直した推定値です。**写真の基準の読みはAI（Claude）が行い、人による確認はまだです。**
- 霧の水の量、続く長さ、葉のぬれ、道路の見通しの判断には使えません。

## 残っている確かめ

火山カメラ（気象庁）の2026年12月26日以降の画像で、霧島・阿蘇・九重の同一時刻を、v1.1・公開済みv1.2の方式・第27段候補で比較します。元の気象データが届く2027年1月に、v1.1より悪くならないという従来の条件に加え、公開済みv1.2からの変化も評価します。不合格の九州本土補正は候補から除外します。既公開ZIPは維持し、合格した次期版だけに別タグ・別ファイル名を付けます。

## 作り方と記録

v1.1の作り方は [v1.1の説明](https://github.com/zuizui0223/kiri/blob/main/release/realfog-japan-v1.1/README.md)、v1.2の手順と、うまくいかなかった方法も含む全記録は、枝 [`analysis/v1.3-cloud-position-20261226`](https://github.com/zuizui0223/kiri/tree/analysis/v1.3-cloud-position-20261226/docs) の REALFOG17〜27、rf12rc1、kyurank21 にあります。雨のない霧は、すべての霧に対する割合をv1.1のまま保ちました。

## 引用とライセンス

zuizui0223 (2026). *Kiri RealFog Japan v1.2.1 (development candidate; Stage 27): share of hours in fog on the mountains of Japan, 1991–2020.* CC BY 4.0。再配布には `ATTRIBUTION.md` の出典を保ってください。

## English notes

**Stage 27 development candidate for v1.2.1, not the published v1.2.** The published v1.2 changed 1,789 cells and never contained the rejected blanket high-Honshu correction. The provisional v1.2 names below refer to the candidate. Rebuild the archive and validate against both v1.1 and the released v1.2 method before a new release. This candidate is assembled mountain by mountain: for each group of mountains the method that agreed best with photographs or stations is used, and v1.1 is kept where there is no evidence (`method` layer). Changed cells: 5,019 of 344,609, mostly in Kyushu. Yakushima is recomputed from the upper-air humidity of the 5 km JMA model and Himawari-9 low cloud; Aso takes the middle of two formulas; eleven photographed slopes are fitted to the photographs. With each camera left out, the mean difference falls from 7.4 to 6.1 points over eleven slopes and from 6.7 to 4.0 over the four in Kyushu. A correction for all high mountains of central Honshu, part of the former candidate, was removed because it failed at a mountain that had not been used (Tateyama): there v1.1 was right, while at three others it is too high by about 0.5 in log-odds. Usable, with the range given, for comparing mountains (also at equal elevation) and elevations within one mountain. Use months with care. Do not compare morning with afternoon outside the photographed slopes, or neighbouring slopes at the same height (no skill). Uncertainty for a mountain without photographs: ±0.34 (two thirds) and ±0.74 (95%) in log-odds, shared by all cells of that mountain. Night hours and the winter of Honshu have not been checked. The reference reading of the photographs was made by an AI model (Claude) and has not been checked by a person.
