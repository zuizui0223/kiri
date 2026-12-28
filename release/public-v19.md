日本全国の山地を対象に、**5〜10月の夜間低層雲の地図（500 m）**を追加しました。昼の地図（500 m・250 m・100 m）はV1.8.1と同じです。データと抽出例は Assets の **slope-cloud-v1.9.zip** に含まれます。

## 夜の地図の使い方

- 2023〜2026年のSuomi-NPP、NOAA-20、NOAA-21の赤外画像を使用しました。日本上空の通過時刻の中央値は午前1時41分です。夜間全体の平均や夜明けの状態を表すものではありません。
- 夜間の低層雲総量には `night_total` を、同じ山の中で標高の影響を除いた比較には `night_low` の同標高差を使ってください。月別総量と品質情報も収録しました。
- **地上の霧や植生への雲の接触は判定できません。**

## 検証

気象台76地点の午前3時の目視記録（1973〜2019年）と比較し、評価地点から40 km以内の観測を較正から外しました。夜間総量の平均絶対誤差は3.08ポイントで、昼の総量に全国共通の補正を加えた場合は4.40ポイントでした。衛星と目視の観測期間は異なり、標高400 m以上は3地点です。

## English

Download **slope-cloud-v1.9.zip** under Assets. V1.9 adds 500 m nighttime low-cloud maps for May–October using 2023–2026 VIIRS observations (median overpass 01:41 JST). The daytime layers are unchanged from V1.8.1. The night layers include seasonal and monthly estimates, local differences at similar elevations, and quality flags. These maps do not measure ground fog or all-night cloud cover.

[README](https://github.com/zuizui0223/kiri/blob/slope-cloud-v1.9/release/slope-cloud-v1.9/README.md) · [Build and validation](https://github.com/zuizui0223/kiri/actions/runs/52282663478) · zuizui0223 · CC BY 4.0 · Please retain the notices in ATTRIBUTION.md.

SHA-256 (`slope-cloud-v1.9.zip`) `39c3953902d99dcdd5fba6dc6e467d89463af3d8b2ae7a62b560b80067ae3de5`