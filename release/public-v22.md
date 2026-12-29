**全国の昼間の低層雲を、5〜10月と11〜4月で同じ約100 m格子で比較できるようになりました。** Assets の **slope-cloud-v2.2.zip** にGeoTIFF 34ファイル、検証表、R・Pythonの地点抽出ツールを収録しました。V2.1の地図と検証表も引き続き利用できます。

## 全国版の使い方

- 季節差は `kiri_slope_cloud_100m_japan_may_oct.tif` と `kiri_slope_cloud_100m_japan_nov_apr.tif` の最終バンド（低層雲総量の推定）で比較できます。同標高の周辺との差と品質区分も各季節に付属します。
- 積雪などで冬の有効範囲は限られます。欠測は頻度ゼロを意味しません。両季節で森林の品質区分1に該当する画素は10,477,739です。品質4は500 m版で補完した値です。
- 夜間は5〜10月の500 m版です。地上霧や植生への雲の接触は判定できません。

## 検証

開発・検証に使った範囲と重ならない森林で、LandsatとTerraの雲頂気圧（680 hPa以上）による代理指標と比較しました。500 m版より可視低層雲頻度の平均絶対誤差と山域内の順位相関がともに改善したのは、夏15山域中15、冬12山域中9でした。平均誤差の減少は夏0.032、冬0.036ポイントです。冬は800 hPa以上に絞ると誤差の改善が不確かになります。この比較は上層雲の下を含む総量を直接検証したものではありません。

## English

Download **slope-cloud-v2.2.zip** under Assets. V2.2 extends the V2.1 Kyushu daytime method across Japan on a 0.001° grid for May–October and November–April. Seasonal estimates, equal-elevation differences and quality flags are included. Snow limits winter coverage. Use the final band of each seasonal file for estimated totals. Validation concerns visible low cloud in forests. The maps do not measure ground fog.

[README](https://github.com/zuizui0223/kiri/blob/slope-cloud-v2.2/release/slope-cloud-v2.2/README.md) · [Validation](https://github.com/zuizui0223/kiri/tree/slope-cloud-v2.2/docs/japan-v21) · [Package checks](https://github.com/zuizui0223/kiri/actions/runs/52434023757) · zuizui0223 · CC BY 4.0 · Please retain the notices in ATTRIBUTION.md.

SHA-256 (`slope-cloud-v2.2.zip`) `d88b9ada5e02d837e3f2f2daffb72a9d7496cbf0637a704995e487a07c619391`