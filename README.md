# kiri slope cloud V1.2

日本の山地斜面に昼間の低い雲がかかる頻度を、ひまわり8号・9号の画像から推定したデータです。雲が地面に接しているかは判定できません。**地表霧の発生率や霧日数には換算できません。**

[**V1.2 データ一式をダウンロード（ZIP・153 MB）**](https://github.com/zuizui0223/kiri/releases/download/slope-cloud-v1.2/slope-cloud-v1.2.zip) · [公開ページ](https://github.com/zuizui0223/kiri/releases/tag/slope-cloud-v1.2) · [全レイヤーと検証結果 / Full guide](https://github.com/zuizui0223/kiri/blob/slope-cloud-v1.2/release/slope-cloud-v1.2/README.md)

**Daytime low-cloud frequency on mountain slopes in Japan.** These maps show low clouds seen from space. They cannot establish whether clouds touched the ground. Use V1.2 for corrected image positions and cloud parallax. [English guide](https://github.com/zuizui0223/kiri/blob/slope-cloud-v1.2/release/slope-cloud-v1.2/README.md#english) · [Python](https://github.com/zuizui0223/kiri/blob/slope-cloud-v1.2/release/slope-cloud-v1.2/example.py) · [R](https://github.com/zuizui0223/kiri/blob/slope-cloud-v1.2/release/slope-cloud-v1.2/example.R)

![5〜10月の全国図。左は上層雲で隠れた観測を含む頻度、右は除外した頻度。共通の色尺度で表示。](docs/v12/comparison.jpg)

左図では上層雲で隠れた時刻を「低い雲が見えなかった」と数え、右図では集計から外しています。どちらも雲の下の実際の状態は分かりません。画像はV1.2の500 m格子を表示用に縮小しました。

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
3. 位置の不確かさを考慮し、単一画素と周囲の平均で結果を比較します。九州で確認した500 m版の実効的な細かさは約2.5 kmです。雲の位置が北へ約500 mずれる可能性も残ります。

**検証の範囲**　500 m版では74区画中72区画が基準を満たしました。同標高での差とSentinel-2との相関の中央値は0.64でした。100 m版を開発に使っていない森林4山域で評価したところ、Landsatとの平均相関は0.48でした。衛星間の検証は10時30分が対象です。

**上層雲の扱い**　検証合格区画内で比較できた898,267画素では、2通りの頻度の順位相関は0.957でした。一方、`warm` の上位25%に入る画素のうち、`warm_corrected` でも上位25%に残ったのは75.8%です。[区画別の比較表とGIS用レイヤーの作り方](docs/v12/README.md)

## バージョンと引用

V1・V1.1には最大数百 mの位置ずれがあります。V1.2では画像の位置と雲頂高度による視差を補正し、100 m版も再計算しました。再解析にはV1.2のZIPを使用してください。GitHubの Source code にはデータ本体が含まれません。

> zuizui0223 (2026). *kiri slope cloud V1.2: daytime low-cloud frequency on the mountain slopes of Japan (500 m and 100 m).* [GitHub Releases](https://github.com/zuizui0223/kiri/releases/tag/slope-cloud-v1.2).

データはCC BY 4.0です。再配布時には[原データの出典と利用条件](https://github.com/zuizui0223/kiri/blob/slope-cloud-v1.2/release/slope-cloud-v1.2/ATTRIBUTION.md)を保持してください。[引用情報](CITATION.cff) · [解析方法](https://github.com/zuizui0223/kiri/tree/slope-cloud-v1.2/docs)
