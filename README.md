# kiri slope cloud V1.6

日本の山地斜面に昼間の低い雲がかかる頻度を、ひまわり8号・9号、韓国の衛星GK2A、NASAの衛星TerraとAquaの画像から推定したデータです（500 m・250 m・100 m）。雲が地面に接しているかは判定できません。**地表霧の発生率や霧日数には換算できません。**

[**V1.6 データ一式をダウンロード（ZIP・208 MB）**](https://github.com/zuizui0223/kiri/releases/download/slope-cloud-v1.6/slope-cloud-v1.6.zip) · [公開ページ](https://github.com/zuizui0223/kiri/releases/tag/slope-cloud-v1.6) · [全レイヤーと検証結果 / Full guide](https://github.com/zuizui0223/kiri/blob/slope-cloud-v1.6/release/slope-cloud-v1.6/README.md)

> **V1.3.1の1時間ごとの層を使った方へ**：V1.3.1の `kiri_slope_cloud_hourly_500m.tif` には誤りがありました（北〜東向きの海岸から約2 km以内で低すぎ、残雪のある高山で高すぎ）。V1.3.2以降で直したので、差し替えてください。V1.3.1のほかのファイルには影響ありません。[詳しい説明](https://github.com/zuizui0223/kiri/blob/slope-cloud-v1.3.2/docs/GK2A_FIX.md)
>
> **Correction:** the hourly file of V1.3.1 was too low near coasts facing north to east and too high on high mountains with late snow. It is corrected from V1.3.2 on; please use V1.6.

**Daytime low-cloud frequency on mountain slopes in Japan.** These maps show low clouds seen from space. They cannot establish whether clouds touched the ground. V1.5 added a finer morning map (100 m) and an early-afternoon map (250 m); V1.6 adds an estimate of the total low-cloud amount, including cloud hidden under high cloud. [English guide](https://github.com/zuizui0223/kiri/blob/slope-cloud-v1.6/release/slope-cloud-v1.6/README.md#english) · [Python](https://github.com/zuizui0223/kiri/blob/slope-cloud-v1.6/release/slope-cloud-v1.6/example.py) · [R](https://github.com/zuizui0223/kiri/blob/slope-cloud-v1.6/release/slope-cloud-v1.6/example.R)

![5〜10月の全国図。左は上層雲で隠れた観測を含む頻度、右は除外した頻度。共通の色尺度で表示。](docs/v13/comparison.jpg)

左図では上層雲で隠れた時刻を「低い雲が見えなかった」と数え、右図では集計から外しています。どちらも雲の下の実際の状態は分かりません。画像は500 m格子を表示用に縮小しました（この2つの層はV1.3.2からV1.6まで同じ値です）。

## 研究目的に合わせた選び方

| 調べたいこと | 最初に使うデータ | 確認すること |
|---|---|---|
| 離れた山どうし・全国での、雲の量と生物の分布の関係 | **総量の推定** `kiri_slope_cloud_500m_total_estimate.tif` | `warm_corrected` に替えて結論が変わるか。標高と雲の関係を調べるのには使わない（標高の傾きの一部は式が入れたもの） |
| 同じ標高でも雲のかかりやすい場所 | 500 m版の `equal_elevation_difference` | 正の値は周辺の同標高地点より高頻度。地形や気候の影響は残ります |
| 雲が朝に多いか、昼すぎに多いか | 1時間ごとの層 `kiri_slope_cloud_hourly_500m.tif`（8〜15時） | 韓国の衛星GK2Aから作成。合格は72区画中59。残雪のある高山は値なし。雲の量と一緒に使います |
| 1つの山の中の細かな差（朝） | 100 m版 `kiri_slope_cloud_100m.tif` | 地形・Sentinel-2・MODISを用いた推定値。5〜10月の10時30分に限ります |
| 1つの山の中の細かな差（昼すぎ） | 250 m版 `kiri_slope_cloud_250m_early_afternoon.tif` | 同じく推定値。13時ごろ（場所により12時20分〜13時40分）に限ります |
| 地表霧の発生や霧水の供給量 | 地上の視程・霧・霧水観測を別途使用 | 本製品だけでは推定できません |

500 m版は日本時間8時・10時30分・12時・15時を集計しました。対象期間は2020年8月〜2022年11月と2023年8月〜2026年11月です。1時間ごとの層は、2023年8月〜2026年10月の5〜10月です。観測年数は月によって異なるため、長期平年値としては使えません。

## 地図を解析する前に

1. ZIPを展開し、同じフォルダで `example.R` または `example.py` を実行します。GeoTIFFはEPSG:4326です。頻度と差の生値には0.0001を掛けます。Rのterraは自動換算するため二重に掛けないでください。
2. 500 m版の品質ファイルの第1層で、まず検証合格区画（値1）に絞り、各レイヤーの欠測値も除きます。合格は1度区画単位です。画素ごとの正確さを保証するものではありません。
3. 単一画素だけでなく、周囲の数画素の平均でも結果を比較します。九州で確認した500 m版の実効的な細かさは約2.5 kmです。
4. 上層雲で「隠れた」時刻を、晴れと同じに扱わないでください。地上の日照は、低い雲の時刻と同じくらい少なくなっています。

**検証の範囲**

| 確かめた相手 | 時刻 | 結果 |
|---|---|---|
| **[一度も使っていない14山域](https://github.com/zuizui0223/kiri/tree/results/holdout14)のLandsat**（100 m版） | 10時30分 | まわり約2.5 kmとの差の相関0.43（標高だけなら0.31）。Landsatの雑音を補正すると0.87 |
| **同じ14山域のVIIRS**（250 m版） | 13時ごろ | 同じく0.59（標高だけなら0.40）。雑音を補正すると0.87 |
| **[気象台の目視の下層雲量](https://github.com/zuizui0223/kiri/tree/results/synop-low)**（総量の推定） | 9・12・15時 | 式に使っていない75地点で誤差3.0ポイント、ずれ+0.8。山の12地点（420〜1,946 m）で誤差2.1ポイント |
| **[森林以外の土地](https://github.com/zuizui0223/kiri/tree/results/openland)**（同じ500 m画素の中の森林の部分のLandsatを正解に） | 10時30分 | 森林以外によるずれは平均0.0ポイント（30山域、95%区間 −0.3〜+0.3。500 m版の土地の種類別では草地−1.0〜裸地・市街地+1.5）。森林以外が20〜50%の画素でも、雑音を補正した相関は0.91（43山域、100 m版。森林は0.94） |
| [新しい12山域のLandsat](https://github.com/zuizui0223/kiri/tree/results/holdout12-fix)（500 m版。2つの衛星を合わせる判断に使用） | 10時30分 | まわりとの差の相関は約5 kmで0.45、約2.5 kmで0.36 |
| これまでの17山域のLandsat（採否の判断に使用） | 10時30分 | 約5 kmで0.57、約2.5 kmで0.44 |
| **[気象台など149地点の日照計](https://github.com/zuizui0223/kiri/tree/results/dawn-fix)**（5〜8月、ほとんどが平地） | 1時間ごとの層（8〜15時） | 「晴れ」の時の日照は晴天の91〜93%、「低い雲」の時は29〜37% |
| 日付の2分割とSentinel-2（区画の合否） | 2分割は全時刻、Sentinel-2は10時30分 | 山のある74区画中73区画が基準を満たす |
| [韓国の衛星GK2A](https://github.com/zuizui0223/kiri/tree/results/gk2a-morning)（V1.3で確認） | 8時・10時30分（ひまわりだけの値） | 同じ日どうしの相関は8時 0.92、10時30分 0.89。74区画すべてで一致 |
| [VIIRS](https://github.com/zuizui0223/kiri/tree/results/afternoon-fix)（13時30分ごろ、2020〜2026年の5〜10月、1,615場面） | 12時・15時 | 「同じ標高での差」の相関の平均0.79、72区画すべてで同じ向き |
| 気象庁の山の湿度計（99地点、V1.3で確認） | 昼 | 標高をそろえても、低い雲の多い地点ほど空気が湿っている。数十km離れた地点間の違いでは、気候データCHELSAに足す情報は確かめられない |

GK2Aとの比較は、雲の判定の規則と太陽の向きが共通で、同じ日どうしです。雲の位置は確かめられますが、共通の誤判定は見つけられません。「低い雲」と判定した時刻の24〜35%（時刻による）では、前後1時間の半分以上で日が差していました。

**細かい地図を使える土地**　森林が全くない広い草原・農地と、標高2,500 m以上の岩場・草地は、直接は確かめていません。100 m版ではなく500 m版を使ってください。

**上層雲の扱い**　検証合格区画内で比較できた900,092画素では、2通りの頻度の順位相関は0.958でした。一方、`warm` の上位25%に入る画素のうち、`warm_corrected` でも上位25%に残ったのは76.0%です。V1.6の総量の推定では、上位25%に残るのは約半分です。[区画別の比較表とGIS用レイヤーの作り方](docs/v13/README.md)

## バージョンと引用

解析にはV1.6のZIPを使用してください。V1・V1.1には最大数百 mの位置ずれ、V1.2には10時30分の雲の北への約500 mのずれ、V1.3には8時と15時の約2 kmごとの縞、V1.3.1には1時間ごとの層の誤りがあります。V1.3.2以降に、既存の500 m版の値の変更はありません。V1.5で100 m版を作り直して250 m版を加え、V1.6で総量の推定を加えました。V1.4は公開していません（改善が確かめられなかったため）。GitHubの Source code にはデータ本体が含まれません。

> zuizui0223 (2026). *kiri slope cloud V1.6: daytime low-cloud frequency on the mountain slopes of Japan (500 m, 250 m and 100 m).* [GitHub Releases](https://github.com/zuizui0223/kiri/releases/tag/slope-cloud-v1.6).

データはCC BY 4.0です。再配布時には[原データの出典と利用条件](https://github.com/zuizui0223/kiri/blob/slope-cloud-v1.6/release/slope-cloud-v1.6/ATTRIBUTION.md)を保持してください。[引用情報](CITATION.cff) · [解析方法](https://github.com/zuizui0223/kiri/tree/slope-cloud-v1.6/docs)
