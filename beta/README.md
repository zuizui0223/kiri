# Kiri MCI v1.0.0-beta.1 — 研究用・未較正の山岳雲中指数

[検証ノートとデータの読み方](validation.md) ｜ [全球地形判定](https://github.com/zuizui0223/kiri/actions/runs/49936637012) ｜ [全球入力台帳と地図](global/README.md)

**手法と出力仕様を固定。全球収録と公開は未完了。** 確率や実測の霧日数への換算は避ける。現段階の用途は山域スケールの環境比較と、独立した空間検証を伴う研究。新しい診断や機械学習による較正は別版で扱う。

## 固定する計算

- 基準は[全球サンプル第4弾](https://github.com/zuizui0223/kiri/commit/c970b2a7a7cb8cb6cfab7e1589170f2a48c45454)の kiri/mci.py、scripts/mci_pilot.py、mci_era5.py、mci_sweep.py と mci_sweep.c、mci_tile_bounds.py、global_tile_pilot.py、mci_render_b04.py。GitHub上のコミットで固定する。全球化で分割や入出力を変える際も標本タイルで数値の一致を確認する。
- 1991〜2020年。各年月の開始日は1＋（3×（12×年＋月）を7で割った余り）、そこから7日おきに4日、各日UTC 0〜21時の3時間間隔。計11,520時刻の標本による平年値。全毎時刻の集計ではない。
- ERA5の0.25度モデル面88〜137の雲量を50 m間隔の高度表に集計し、地表高度で評価する。GLO-90 DSMとESA WorldCover 2021を使用。Kapos 1〜6相当、30秒角ブロックでの地形近似、7 km起伏はタイル端で切れる。山岳候補には水域、氷域、土地被覆データの対象外などが残り得る。
- EPSG:4326、1度タイル、3秒角、1200×1200、北上、画素面積登録。90 mは名目格子間隔であり、雲の有効な水平解像度を表さない。地形に伴う格子内変化の多くは標高に由来する。
- 主ファイルは TILE_1991_2020_strict.tif、DEFLATE圧縮のuint16 COG。65535を先に欠測として除き、残りに0.00002を一度だけ掛けて0〜1へ戻す。昼は太陽高度が正、夜は0度以下。年平均は平年の月日数で加重する。1が年、2〜13が1〜12月、14と15が全年の昼・夜、16〜27が各月昼、28〜39が各月夜。uint8への量子化は研究用配布に採用しない。
- TILE_1991_2020_support.tif はuint8の1バンド。0は対象外、1は全39値が有限で最下層代用の寄与なし、2は代用あり、3は未解決。主ファイルは1のみ有効。各タイルのJSONに判定別画素数と配列ハッシュを記録する。
- 地点間の相対順位も保証されない。[試験観測所の報告](https://github.com/zuizui0223/kiri/blob/3fbc2ae3ff7b531756df9f3075d54a1966bcf962/docs/mci_index_pilot/README.md)では50件以上のstrict条件で霧の順位相関0.143、地表条件の緩和で0.418。観測所高度での比較であり配布地図の全球検証とは異なる。時刻の識別、絶対水準、地点間順位を区別する。[Brockenの外部検証](https://github.com/zuizui0223/kiri/blob/a1d87e3e472979255e7ebb214205e7510228f3f5/docs/MCI_DWD_TRANSFER.md)を参照。

## 収録対象の台帳

[元のGLO-90一覧](https://github.com/zuizui0223/kiri/actions/runs/49572238577)の26,475候補を candidates.txt に固定。再生成はルートの dem_candidates.csv と cache/ 内の[日本周辺](https://github.com/zuizui0223/kiri/actions/runs/49671308623)・[全球サンプル](https://github.com/zuizui0223/kiri/actions/runs/49687378890)の screen ZIP 20個を用いて python beta/seed.py を実行。reuse.jsonl は425タイルの既存地形判定と列ごとの高度窓。残り26,050候補は100分割、最大20ジョブで判定する。未取得を山岳なしに置換しない。結合時に件数、重複、範囲、エラーを照合し、高度窓を列ごとに統合する。地形判定完了だけでは地図の完成と扱わない。

過去の保存用アーカイブは試作、部分結果、再計算用データが混在する。β版の配布物とは分ける。DOI・一般配布の登録は未実施。

Contains modified Copernicus DEM GLO-90, ESA WorldCover 2021 and Copernicus Climate Change Service ERA5 information.

## 固定前のバックアップ

[保存記録と復元方法](backup/README.md)。7回分250件の元ZIPを11個のアーカイブに格納して未公開保管。地図の重複版を含むため、配布時の一括展開には使用しない。
