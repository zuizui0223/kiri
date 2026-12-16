# 山岳の雲水輸送と風上地形

[前回の斜面投影](MOUNTAIN_FLUX.md)をそのまま再現し、流入方向の地形を別レイヤーにした。2020年2月・7月の各1〜7日 UTC、屋久島46,596画素、佐渡北部25,555画素。元の大気はERA5の10格子。3秒角は地形の出力間隔。実際の風速減衰、迂回・上昇流、降水量、霧水沈着量は未推定。

## 方法
各画素から見た風上（風ベクトルの逆方向）の地形の最大仰角を求める。300 mから100 mおきに標高を双線形補間し、水平から下は0°。半径1、3、5 km、北を起点に32方位（感度分析16方位）。ERA5の風を各時刻の地表高度に補間し最寄りの方位を使った。佐渡の南隣N37E138を連結し、全視線が標高データ内に収まることを検査。元の格子点を4点平均で画素中心に合わせ、前回の対象画素の標高と0.0001 m以内で一致した。

毎時の潜在斜面フラックスを重みにして、仰角が10°以上の時間帯に対応するフラックスの割合を計算した。0.3〜5 kmで10°、5°、15°を試した。10°は探索用。値が大きいほど風上に高い地形が見える条件で輸送が集中した。斜面フラックスが小さい場所でも割合は高くなり得る。0のとき割合は欠測。高仰角時の寄与を全て除く極端な感度分析も実施。物理補正として適用しない。

|地域と週|仰角10°以上に対応した輸送割合|除外前後の上位20%域の重複|
|---|---:|---:|
|屋久島 2月|9.6%|90.6%|
|屋久島 7月|15.5%|86.7%|
|佐渡北部 2月|7.5%|93.2%|
|佐渡北部 7月|9.9%|90.3%|

山域合計は面積加重フラックスの比。上位域は緯度余弦で水平面積を近似し、境界の同順位は按分。屋久島7月で角度を5°、15°とすると輸送割合は31.3%、5.8%。方位数より仰角の選択に敏感。上位域の重複は5°で73.5%、15°で94.9%。

## 屋久島の比較候補
7月600〜800 m帯、南西向き（202.5〜247.5°）、週平均斜面投影0.05 g/(m² s)以上の852画素から、輸送割合70%以上と10%以下を対応付け。標高差10 m、傾斜差2°、方位差5°、輸送差0.01 g/(m² s)以内かつ格子距離5画素以上。各差を許容幅で割ったユークリッド距離順に重複なしで選択。68組のうち、方位を丸めず距離刻み100 mと50 mの両方で基準を満たした62組を候補とした。対照差は選択条件による。空間的に独立な検証事例ではない。現地アクセスや植生、局所風の照合は未実施。図は再計算後も残った最初の組で、地形断面は固定225°。

## 製品と再現
horizon 内のGeoTIFFはEPSG:4326、欠測−9999。順に元の斜面フラックス（g/m²/s）、1、3、5 kmそれぞれの加重平均仰角（度）と10°以上の寄与割合（0〜1）の組、5 kmの仰角10°未満の寄与分（全168時点が分母）。sensitivity.csv は全条件、bands.csv は200 m帯、pairs.csv は初期候補、pair_check.csv は毎時風向による照合。retained=1 のみ両距離刻みで残った候補。row,colは0始まり。座標は画素中心。

Kiri_Horizon.zip のルートで NumPy、SciPy、rasterio、Matplotlib を使用。地形はCopernicus GLO-90のN30E130、N38E138、N37E138（https://copernicus-dem-90m.s3.amazonaws.com/）。入力と出力のSHA256はmanifest.jsonに収録。

    python -m scripts.mountain_horizon
    python -m scripts.horizon_pairs
    python -m scripts.check_horizon_pairs
    python -m scripts.plot_mountain_horizon
    python -m unittest discover -s tests

Copernicus WorldDEM-90 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.
Derived terrain products produced using Copernicus WorldDEM-90 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.
