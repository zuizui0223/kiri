# 九州56–57　公開資料で山頂の雲を比較

[衛星の実行](https://github.com/zuizui0223/kiri/actions/runs/53279357169) · [カメラ](https://github.com/zuizui0223/kiri/actions/runs/53279448706) · [再確認](https://github.com/zuizui0223/kiri/actions/runs/53279541458)

RF66の国土地理院山頂座標7点を固定。rc2の全点がmethod=1。2023〜25年5〜10月の[Copernicus Sentinel-2 L2A](https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a)を雲量で選別せず、全山頂にある同日116日（812地点日、11:08 JST）のみ使用。各山頂のrc2格子を覆うUTM外接窓でSCL 8・9・10が有効画素（2〜11）に占める面積割合を求め、各年月の平均を18か月等重みで平均。denseはクラス9のみ。観測日一覧はActionsのsamples.csv。Contains modified Copernicus Sentinel data 2023–2025. rc2は1991–2020年の地図で同時観測ではない。

[標高差50 m以内の6組](stability.csv)のうち4組で3年とも衛星雲被覆差の符号が一致。市房山は国見岳より11.73ポイント、祖母山は国見岳より8.51ポイント高い。両方ともrc2の9時と12時の霧頻度差と同方向。対して江代山と大崩山では衛星とrc2の方向が逆。linear1108は9時と12時からの参考線形補間。lo,hiは年月内で同日の7地点を一緒に復元抽出した5,000回の2.5・97.5百分位。時系列相関や多重比較を調整していない探索結果。山をまたぐ比較を含み、地点の繰り返しもある。

上層雲を含むため視程1 km未満の検証には使えない。特に市房山と国見岳の差が霧にも出るかを今後の直接観測で優先する。地図への新規補正はゼロ。

[宮崎県の公開ページ](https://www.pref.miyazaki.lg.jp/dorohozen/shakaikiban/kotsu/20231215160127.html)の6カメラは2回とも接続切断。国交省側の参考ページで取得したのは欠測表示のみ。観測数0、晴天として扱わない。画像は配布しない。再計算は衛星成果物をout56に展開し scripts/kyu56_stability.py を実行。
