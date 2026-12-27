# これまでに試した手法の一覧（重複を避けるため、2026-12-27に全ブランチの文書約700件を見出しと結論で確認）
「結論」は各文書に書かれた判定。詳しくは各ブランチの文書を読むこと。
|目的|試したこと|主な場所|結論|
|---|---|---|---|
|地上の霧を当てる|ERA5の雲と標高（MCI）、湿度、凝結高度、風上の地形、谷・盆地、逆転層|product/mci-*、analysis/kyushu-*、japan-*、inversion-*|順位は一部合うが、局ごとの頻度は安定しない。製品は霧と呼ばない|
|地上の霧を機械学習で当てる|MLP、CNN、GAM、XGBoost、積み重ね、台湾式＋深層学習、90 m化|fog-mlp-pilot、kyushu-fog-gam-xgb、docs/FOG_ML、FOG_MAP90、FOG_RES|κ 0.11で不合格。90 m版は参考|
|衛星だけで接地を判定|ひまわりの雲・相・雲頂、雲底との比較|docs/SAT_CONTACT_ABLATION、PLANT_FOG|空振り76〜92%。接地の地図は作らない|
|20 mの雲頻度|Sentinel-2の雲、森林・裸地の偏り|s2-*、docs/S2_*、ESA_COMPARISON|裸地・海岸で高めに誤る。森林の比較用に使う|
|気象と地形から斜面の雲を推定|勾配ブースティング|docs/SLOPE_MODEL、SLOPE_CHECK|見えている雲は一部説明できるが、確認試験で不合格|
|斜面の雲頻度（500 m）|V1、V1.1（期間を2倍）、V1.2（視差）、V1.3（雲頂高度をなめらかに）|docs/SLOPE_*|採用・公開|
|視差の残り|高度±500 m、補間、L2の位置、欠けの補い|v1.3-northshift-wind|V1.3で解決|
|風の向きと地形|向き別の起伏、風で補正|v1.2-parallax-wind、SLOPE_V12_CONTROLS|風の効果は確かめられない|
|100 m化|地形＋Sentinel-2＋500 m版の学習|docs/FINE100、FINE_JAPAN|採用・公開（推定値）|
|上層雲の下の雲|ERA5の木、地域ごとの重み、平均の固定、前後の画像の動き、10分間隔の動き、天気、レーダー・ライダー、周囲の雲|hidden-*、v14-*、vertical-*|進行中。独立した観測なしには採用しない|
|検証|Landsat、Sentinel-2、VIIRS（昼すぎ）、GK2A（8時）、気象庁の湿度計、中国の2 km霧データ|docs/SLOPE_VIIRS、SLOPE_GK2A、PLANT_FOG、NJIAS_COMPARE|V1.3は合格|
|2つの衛星の合成|V1.3にGK2Aとの差を足す|docs/TWO_SAT|効果ほぼ0。不採用|
|植物|ナツツバキ3種、ブナ・シダ・コケシノブなど|stewartia-*、docs/PLANT_*、kyushu-epiphytes|V1.3とコケシノブ類に弱い正の関係。ほかは確かめられない|
## まだ誰も試していないこと（2026-12-27時点）
1. 上層雲の印が作る2 kmの縞を直す（docs/STRIPE_PLAN.md、計算中）。
2. **観測による「何時に雲が来るか」**の500 m地図。これまでの日変化は、ERA5（docs/HOURLY_MOUNTAIN、2週間分）と測候所だけ（docs/DIURNAL_PLAN.md）。
