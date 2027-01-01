# RealFog Kyushu V1.3 candidate

作者 zuizui0223。九州4山域の検証用固定地図。正式版ではない。RealFog Japan V1.2の5〜10月9・12・15時（日本時間）の平均霧頻度に、山域別の局所補正を施した。気象の基準期間が異なるため、統一期間の平年値や特定年の実測値として扱わない。

RealFog_Kyushu_v1.3_candidate.tif は EPSG:32652、100 m格子、欠測−9999。山域ごとの20.1 km四方のうちDSM標高600 m以上でV1.2が有効な格子だけを収録。範囲外は霧頻度0ではない。100 mは出力間隔で、独立した100 mの観測を意味しない。

1. 候補の頻度（0〜1）
2. 同一格子に割り当てたV1.2の頻度（0〜1）
3. 山域番号（1 阿蘇、2 霧島、3 九重、4 屋久島）
4. DSM標高（m）

阿蘇はV1.2、霧島は第44段方位別の湿潤化、九重は第46段の年係数なしの固定版、屋久島は第43段の上昇流50%。九重は山域平均も下げた。補正の気象はERA5で、霧島・屋久島は2007〜2014年、九重は2007〜2012年の地形順位と2007〜2014年の雲層補正を使用。windows.csvは格子数と元図上の位置、bands.csvは50 m帯別平均。出典は[RealFog Japan V1.2](https://github.com/zuizui0223/kiri/releases/tag/realfog-japan-v1.2)と[検証手順](https://github.com/zuizui0223/kiri/tree/analysis/v1.3-cloud-position-20261226/docs/kyu47)を参照。