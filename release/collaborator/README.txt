霧と低い雲のデータ（共同研究用）

【ファイル】
RealFog_Japan_v1.2_fog_by_month.tif               霧の割合、1〜12月（1〜12番目の層）。標高600 m以上だけ
RealFog_Japan_v1.2_fog.tif                        霧の割合、5〜10月、11〜4月、年（1〜3番目の層）
RealFog_Japan_v1.2_fog_without_rain_by_month.tif  雨のない霧、1〜12月
RealFog_Japan_v1.2_method.tif                     1＝その場所での直しなし、2〜4＝写真などで直した所
kiri_slope_cloud_500m_total_by_month.tif          昼の低い雲の割合、5〜10月（1〜6番目の層。7月は3、8月は4）。標高600 m未満にもある
fog_ready.R                                       自分の調査地点で使えるかを調べるプログラム
survey_example.csv                                試すための作り物の調査（本物の観測ではない）

霧＝視程1 km未満の時間の割合（1991〜2020年の平均）。低い雲＝空に低い雲があった昼の時間の割合（2020〜2026年）。低い雲は霧ではない。
どちらも約500 m格子、緯度経度（EPSG:4326）。元の値に0.0001を掛けると割合（0〜1）。Rのterraは自動で掛けるので、二重に掛けない。値なしは65535。

【使い方】（Rで。座標はどこにも送られない）
install.packages("terra")
このフォルダで：
  Rscript fog_ready.R survey.csv kiri_slope_cloud_500m_total_by_month.tif 3,4     7・8月の低い雲
  Rscript fog_ready.R survey.csv RealFog_Japan_v1.2_fog_by_month.tif 7,8          7・8月の霧
結果は画面と fog_ready_report.txt に出る（2回目で上書きされる）。地点600か所で1分くらい。
survey.csv の列：lon, lat（度）, elevation（m）, presence（1＝いた、0＝探したがいなかった）。mountain（山の名前）、気温、雨などの列も足せる。

【守ること】
1. 山を20以上入れる。 2. 標高を一緒に入れる。 3. 近い斜面どうし、ある年・ある日の比較には使わない。
4. 佐渡島の山では、霧の地図は観測の約半分しか出ない。佐渡の霧の量は、現地の観測を使う。

【引用】
zuizui0223 (2026). Kiri RealFog Japan v1.2. CC BY 4.0. https://github.com/zuizui0223/kiri/releases/tag/realfog-japan-v1.2
zuizui0223 (2026). kiri slope cloud V2.2. CC BY 4.0. https://github.com/zuizui0223/kiri/releases/tag/slope-cloud-v2.2
元のデータの出典は ATTRIBUTION_fog.md と ATTRIBUTION_low_cloud.md。
霧の地図は、2027年1月の確かめの後に新しい版（v1.3）を出す予定。論文の最後の計算は、その版でやり直す。
