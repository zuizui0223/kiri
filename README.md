# kiri slope cloud V1.3.1

日本の山地斜面に昼間の低い雲がかかる頻度を、ひまわり8号・9号の画像から推定したデータです。雲が地面に接しているかは判定できません。**地表霧の発生率や霧日数には換算できません。**

[**V1.3.1 データ一式をダウンロード（ZIP・184 MB）**](https://github.com/zuizui0223/kiri/releases/download/slope-cloud-v1.3.1/slope-cloud-v1.3.1.zip) · [公開ページ](https://github.com/zuizui0223/kiri/releases/tag/slope-cloud-v1.3.1) · [全レイヤーと検証結果 / Full guide](https://github.com/zuizui0223/kiri/blob/slope-cloud-v1.3.1/release/slope-cloud-v1.3.1/README.md)

> **訂正（2026-12-27）**：V1.3.1の1時間ごとの層（`kiri_slope_cloud_hourly_500m.tif`）は、北〜東向きの海岸から約2 km以内で低すぎ、残雪のある高山で高すぎます（どちらも10ポイント以上。約1.5万画素と約900画素）。そこでは使わないでください。V1.3.2で直します。ほかのファイルには影響ありません。[詳しい説明](https://github.com/zuizui0223/kiri/blob/analysis/v1.3-cloud-position-20261226/docs/GK2A_FIX.md)
>
> **Correction:** the hourly file of V1.3.1 is too low within about 2 km of coasts facing north to east and too high on high mountains with late snow. Do not use it there; V1.3.2 will replace it. The other files are not affected.

**Daytime low-cloud frequency on mountain slopes in Japan.** These maps show low clouds seen from space. They cannot establish whether clouds touched the ground. V1.3.1 removes the ~2 km stripes of V1.3 and adds hourly layers. [English guide](https://github.com/zuizui0223/kiri/blob/slope-cloud-v1.3.1/release/slope-cloud-v1.3.1/README.md#english) · [Python](https://github.com/zuizui0223/kiri/blob/slope-cloud-v1.3.1/release/slope-cloud-v1.3.1/example.py) · [R](https://github.com/zuizui0223/kiri/blob/slope-cloud-v1.3.1/release/slope-cloud-v1.3.1/example.R)

![5〜10月の全国図。左は上層雲で隠れた観測を含む頻度、右は除外した頻度。共通の色尺度で表示。](docs/v13/comparison.jpg)

左図では上層雲で隠れた時刻を「低い雲が見えなかった」と数え、右図では集計から外しています。どちらも雲の下の実際の状態は分かりません。画像はV1.3.1の500 m格子を表示用に縮小しました。

## 研究目的に合わせた選び方

| 調べたいこと | 最初に使うデータ | 確認すること |
|---|---|---|
| 生物の分布と暖候期の低層雲の関係 | 500 m版の `warm` | `warm_corrected` に替えて結論が変わるか |
| 同じ標高でも雲のかかりやすい場所 | 500 m版の `equal_elevation_difference` | 正の値は周辺の同標高地点より高頻度。地形や気候の影響は残ります |
| 雲が朝に多いか、昼すぎに多いか | 1時間ごとの層 `kiri_slope_cloud_hourly_500m.tif`（8〜15時） | 上の訂正を確認。韓国の衛星GK2Aから作成。合格は74区画中60。雲の量と一緒に使います |
| 森林内の細かな空間差 | 100 m版の `warm_1030` | 地形とSentinel-2を用いた推定値。5〜10月の10時30分に限ります |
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
| **[新しい12山域のLandsat](https://github.com/zuizui0223/kiri/tree/results/holdout12)**（公開後に追加。製品づくりに一度も使っていない森林） | 10時30分 | まわりとの差の相関は約5 kmで0.40、約2.5 kmで0.31。V1.2→V1.3→V1.3.1の改善はどちらも再現。100 m版は12山域すべてで標高だけ・500 m版を上回る（平均0.45、Landsatの雑音を補正すると0.86） |
| これまでの17山域のLandsat（採否の判断に使用） | 10時30分 | 約5 kmで0.54、約2.5 kmで0.41 |
| **[気象台など149地点の日照計](https://github.com/zuizui0223/kiri/tree/results/dawn)**（公開後に追加。5〜8月、ほとんどが平地） | 1時間ごとの層（8〜15時） | 「晴れ」の時の日照は晴天の91〜93%、「低い雲」の時は29〜38% |
| 日付の2分割とSentinel-2（区画の合否） | 2分割は全時刻、Sentinel-2は10時30分 | 山のある74区画中73区画が基準を満たす |
| [韓国の衛星GK2A](https://github.com/zuizui0223/kiri/tree/results/gk2a-morning)（V1.3で確認） | 8時・10時30分 | 同じ日どうしの相関は8時 0.92、10時30分 0.89。74区画すべてで一致 |
| VIIRS（2026年9月25日〜11月30日、V1.3で確認） | 12時・15時 | 73区画中72区画で同じ向き |
| 気象庁の山の湿度計（99地点、V1.3で確認） | 昼 | 標高をそろえても、低い雲の多い地点ほど空気が湿っている。数十km離れた地点間の違いでは、気候データCHELSAに足す情報は確かめられない |

GK2Aとの比較は、雲の判定の規則と太陽の向きが共通で、同じ日どうしです。雲の位置は確かめられますが、共通の誤判定は見つけられません。「低い雲」と判定した時刻の2〜4割では、前後1時間の半分以上で日が差していました。

**上層雲の扱い**　検証合格区画内で比較できた900,092画素では、2通りの頻度の順位相関は0.957でした。一方、`warm` の上位25%に入る画素のうち、`warm_corrected` でも上位25%に残ったのは75.5%です。[区画別の比較表とGIS用レイヤーの作り方](docs/v13/README.md)

## バージョンと引用

再解析にはV1.3.1のZIPを使用してください。V1・V1.1には最大数百 mの位置ずれ、V1.2には10時30分の雲の北への約500 mのずれ、V1.3には8時と15時の約2 kmごとの縞があります。頻度の変化は平均0.2ポイントで、「同じ標高での差」のV1.3との相関は0.99です。GitHubの Source code にはデータ本体が含まれません。

> zuizui0223 (2026). *kiri slope cloud V1.3.1: daytime low-cloud frequency on the mountain slopes of Japan (500 m and 100 m).* [GitHub Releases](https://github.com/zuizui0223/kiri/releases/tag/slope-cloud-v1.3.1).

データはCC BY 4.0です。再配布時には[原データの出典と利用条件](https://github.com/zuizui0223/kiri/blob/slope-cloud-v1.3.1/release/slope-cloud-v1.3.1/ATTRIBUTION.md)を保持してください。[引用情報](CITATION.cff) · [解析方法](https://github.com/zuizui0223/kiri/tree/slope-cloud-v1.3.1/docs)
