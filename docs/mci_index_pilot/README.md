# Kiri MCI Index • 屋久島周辺 N30E130 試作

2011–2020年の既存試算のみ。全球平年値・霧確率・90 m実効精度は未検証。配布判定は保留。
年、1–12月、期間全体の昼、夜の順で15バンド。各画素はERA5の雲量をDSM高度で評価した未較正指数。Kapos 1–6かつモデル地表下の寄与ゼロに限定。島外を含む1度タイル。地形判定は境界で近似。
保存値の読み取り時にNoDataを先に除き、GDALで未変換の場合のみscaleを掛ける。
uint8 preview は255欠測、0.005刻み。1月に16.31%がゼロに丸まる。分析用のpilotはuint16、65535欠測、0.00002刻み。
byte.txt / checks.txt は各バンド、有効数、最大絶対変換誤差、ゼロ割合。元データはCopernicus GLO-90、ESA WorldCover 2021、C3S ERA5の加工物。
GitHub zuizui0223/kiri Actions 49179663232 artifact 16704485815 を展開し、GDALとnumpyで python encode.py N30E130_mci_v1_pilot.tif preview.tif を実行。分析用は encode16.py を使用。

## 地点間の順位
Actions 49279061416 artifact 16748617909 または docs/mci_transfer/mci_transfer_corrected_results.zip を展開。pandasとscipyで python rank.py panel/panel.csv.gz > ranks.txt。
1995、2005、2015、2018年の利用可能な報告を地点ごとにまとめた探索的評価。観測時期、年月別の件数は地点間で異なる。観測所高度での検証で、地図そのものの独立検証ではない。
strict は熱力学的に有効かつ全補間列で地表下の重みゼロ、surface はプロファイル有効かつ地点がモデル地表以上。y は霧判定、lowvis は視程1 km未満。
集計行は条件、期間、対象、最低件数、地点数、地域数、同時刻のρ、ラベル不明も含む対象パネル平均のρ、同時刻の最下層CFのρ、同時刻のρの地域除外最小・最大。除外範囲は信頼区間ではない。
strict 50件以上で霧ρ=0.143、低視程ρ=0.429。低視程はアルプスを除くと負。surfaceではそれぞれ0.418、0.591。地点選択に依存し、全球の空間順位を保証できない。
