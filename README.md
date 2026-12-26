# kiri slope cloud V1.3

日本の山地斜面に昼間の低い雲がかかる頻度を、ひまわり8号・9号の画像から推定したデータです。雲が地面に接しているかは判定できません。**地表霧の発生率や霧日数には換算できません。**

[**V1.3 データ一式をダウンロード（ZIP・153 MB）**](https://github.com/zuizui0223/kiri/releases/download/slope-cloud-v1.3/slope-cloud-v1.3.zip) · [公開ページ](https://github.com/zuizui0223/kiri/releases/tag/slope-cloud-v1.3) · [全レイヤーと検証結果 / Full guide](https://github.com/zuizui0223/kiri/blob/slope-cloud-v1.3/release/slope-cloud-v1.3/README.md)

**Daytime low-cloud frequency on mountain slopes in Japan.** These maps show low clouds seen from space. They cannot establish whether clouds touched the ground. V1.3 places clouds more accurately than earlier versions. [English guide](https://github.com/zuizui0223/kiri/blob/slope-cloud-v1.3/release/slope-cloud-v1.3/README.md#english) · [Python](https://github.com/zuizui0223/kiri/blob/slope-cloud-v1.3/release/slope-cloud-v1.3/example.py) · [R](https://github.com/zuizui0223/kiri/blob/slope-cloud-v1.3/release/slope-cloud-v1.3/example.R)

![5〜10月の全国図。左は上層雲で隠れた観測を含む頻度、右は除外した頻度。共通の色尺度で表示。](docs/v13/comparison.jpg)

左図では上層雲で隠れた時刻を「低い雲が見えなかった」と数え、右図では集計から外しています。どちらも雲の下の実際の状態は分かりません。画像はV1.3の500 m格子を表示用に縮小しました。

## 研究目的に合わせた選び方

| 調べたいこと | 最初に使うデータ | 確認すること |
|---|---|---|
| 生物の分布と暖候期の低層雲の関係 | 500 m版の `warm` | `warm_corrected` に替えて結論が変わるか |
| 同じ標高でも雲のかかりやすい場所 | 500 m版の `equal_elevation_difference` | 正の値は周辺の同標高地点より高頻度。地形や気候の影響は残ります |
| 森林内の細かな空間差 | 100 m版の `warm_1030` | 地形とSentinel-2を用いた推定値。5〜10月の10時30分に限ります |
| 地表霧の発生や霧水の供給量 | 地上の視程・霧・霧水観測を別途使用 | 本製品だけでは推定できません |

500 m版は日本時間8時・10時30分・12時・15時を集計しました。対象期間は2020年8月〜2022年11月と2023年8月〜2026年11月です。観測年数は月によって異なるため、長期平年値としては使えません。

## 地図を解析する前に

1. ZIPを展開し、同じフォルダで `example.R` または `example.py` を実行します。GeoTIFFはEPSG:4326です。頻度と差の生値には0.0001を掛けます。Rのterraは自動換算するため二重に掛けないでください。
2. 500 m版の品質ファイルの第1層で、まず検証合格区画（値1）に絞り、各レイヤーの欠測値も除きます。合格は1度区画単位です。画素ごとの正確さを保証するものではありません。
3. 単一画素だけでなく、周囲の数画素の平均でも結果を比較します。九州で確認した500 m版の実効的な細かさは約2.5 kmです。8時と15時の地図には、約2 kmごとの弱い縞が残ります。

**検証の範囲**

| 確かめた相手 | 時刻 | 結果 |
|---|---|---|
| 日付の2分割とSentinel-2（区画の合否） | 2分割は全時刻、Sentinel-2は10時30分 | 山のある74区画中72区画が基準を満たす |
| Landsat（森林の17山域） | 10時30分 | 周囲約5 kmとの差の相関 0.52（V1.2は0.42）、約2.5 kmでは0.39（V1.2は0.33） |
| [韓国の衛星GK2A](https://github.com/zuizui0223/kiri/tree/results/gk2a-morning)（2023年8月〜2026年10月の5〜10月、公開後に追加） | 8時・10時30分 | 同じ日どうしの相関は8時 0.92、10時30分 0.89。74区画すべてで一致 |
| VIIRS（2026年9月25日〜11月30日） | 12時・15時 | 73区画中72区画で同じ向き。V1.2との差はわずか |
| 気象庁の山の湿度計（99地点） | 昼 | 標高をそろえても、低い雲の多い地点ほど空気が湿っている。数十km離れた地点間の違いでは、気候データCHELSAに足す情報は確かめられない |
| 100 m版とLandsat（開発に使っていない4山域） | 10時30分 | 平均相関 0.48。V1.2からの改善はごくわずか |

GK2Aとの比較は、雲の判定の規則と太陽の向きが共通で、同じ日どうしです。雲の位置は確かめられますが、共通の誤判定は見つけられません。Sentinel-2はV1.3の作り方を選ぶのにも使ったので、完全に独立な検証ではありません。

**上層雲の扱い**　検証合格区画内で比較できた894,491画素では、2通りの頻度の順位相関は0.955でした。一方、`warm` の上位25%に入る画素のうち、`warm_corrected` でも上位25%に残ったのは75.6%です。[区画別の比較表とGIS用レイヤーの作り方](docs/v13/README.md)

## バージョンと引用

再解析にはV1.3のZIPを使用してください。V1・V1.1には最大数百 mの位置ずれがあり、V1.2でも10時30分の雲が北へ約500 mずれて残っていました。V1.3ではこのずれは見られません。頻度の平均はV1.2とほとんど同じで、「同じ標高での差」の相関は0.96です。GitHubの Source code にはデータ本体が含まれません。

> zuizui0223 (2026). *kiri slope cloud V1.3: daytime low-cloud frequency on the mountain slopes of Japan (500 m and 100 m).* [GitHub Releases](https://github.com/zuizui0223/kiri/releases/tag/slope-cloud-v1.3).

データはCC BY 4.0です。再配布時には[原データの出典と利用条件](https://github.com/zuizui0223/kiri/blob/slope-cloud-v1.3/release/slope-cloud-v1.3/ATTRIBUTION.md)を保持してください。[引用情報](CITATION.cff) · [解析方法](https://github.com/zuizui0223/kiri/tree/slope-cloud-v1.3/docs)
