# 山岳の時間・確率指標に接続できる実入力の監査

監査日: 2026-12-14 JST。対象: `zuizui0223/kiri`。新しい外部観測取得、CI 実行、モデル再学習、commit/push は行っていない。既存のローカル入力、固定 commit のコード、成果文書、既存 Actions artifact を読んだ。機械可読記録は [temporal_input_audit.json](MOUNTAIN_TEMPORAL_INPUT_AUDIT.json)。

## 結論

**時間情報を持つ実観測、独立した外部観測、MCI の較正・検証結果はすでに存在する。** ただし今回の佐渡側 `N38E138` と屋久島側 `N30E130` の DSM+0 m 製品へ、その精度や持続時間を直接引き継げる証拠はない。現在の月別 CF 積算は瞬間値の順序を保持していないため、同じ入力だけで霧のイベント持続時間を復元することもできない。

次に実装できる最小の実指標は、既存の山岳観測点についての **固定時刻の霧報告頻度、既知・未知の件数、欠測率、未知ラベルを含めた上下限** である。隣接する陽性報告の列と、その最初・最後の時刻差も実データから求められる。ただし「連続した報告の時間幅」と「物理的に霧が途切れず続いた時間」は別の量である。

ローカルで凍結した `dd9cbd4…` 以降に上流は進んでいる。最新を読まずに「独立観測なし」「較正なし」とプロジェクト全体へ一般化してはいけない。

## 1. 監査した版と確認の深さ

| 系統 | 固定した commit / run | 確認したもの |
|---|---|---|
| 現在の2タイル原製品 | `dd9cbd4d9b1d86d2d524bcd719915fb195a09e64` / run `49179663232` | 12か月の NPZ・取得 ledger、凍結 core、新旧 core による同一入力再照会 |
| 最新 MCI | `592468b41ad80d4a08771915a8855cf431898bee` | Phase C、修正済み年・地域転移、独立観測成果、実装、manifest |
| 最新 Physics-ML | `f6a1a8223d6d92ce40333d9a8ec6eac91f85525c` | V0.37–40 の実行結果、入力 support、取得 receipt、保存ファイル |
| 既存 fog probability | `c531a023bf6bd6b1dc1a51a72ce24a70cd959263` | `fog_persistence.py`、V0.50–59 等の既存実験記録 |

追加で既存 artifact 3個をメモリ上へ読み、サイズと SHA256 を独立に一致確認した。新しい観測データ取得ではない。

| 読んだ既存 artifact | run / artifact ID | byte数 | SHA256 |
|---|---|---:|---|
| MCI 外部評価一式 | `49295477489` / `16755607589` | 4,758,073 | `3867e41042a52c88755e2316738ba78396de8b4b23fc7cde4982be119c2c8b7d` |
| V0.40 48地点 reference | `49303581044` / `16760855488` | 9,424 | `22ff2abbd60adfc2a11d75307fcc6b23dfc797865783d865fca4918eedd45a29` |
| V0.40 raw+decoded shard 2 | `49303581044` / `16761045295` | 4,232,391 | `a0edb52836e661bc6dd3246fd8e26c47b5bf6e44f7ef50c2dec07a30ac544ccd` |

外部評価 ZIP は全83,755行の正規化観測 CSV、387行の物理特徴 panel、全1,536枠の coverage を読んだ。V0.40 shard は12個すべての8,760行 decoded CSV を読んだ。元 PSV の decoder を再実行したとは主張しない。V0.37 の約154 MBの raw shard、修正済み転移の7 MB ZIP、古い V0.50 系の raw artifact はこの監査では再取得していない。これらの数値は固定した上流結果・機械可読 receipt の証拠として区別する。

## 2. 現在の2タイルから回収できる時間情報

`data/mci_source_months/month_01/month_01.npz` から `month_12` までが実在する。期間は2011–2020、各年各月4日、各日に UTC 0,3,…,21時、月ごと320瞬間値・合計3,840瞬間値。ネイティブ200列、ERA5 0.25°、model levels 88–137、50 m高度表を使い、Copernicus GLO-90 DSM+0 m へ照会している。月間の `s_all` / `n_all` 等は保存されているが、各瞬間・各高度の CF の並びは保存されていない。[現在のsampling監査を含む検証記録](MOUNTAIN_REAL_DATA_VERIFICATION.json)

同じ月平均でも、短い霧が多数回現れた並びと、長い霧が少数回現れた並びがあり得る。取得 ledger の時刻だけではその順序付き状態を復元できない。したがって CF×年間時間、CF×3時間、平均からのイベント回数推定は、この資料だけでは実測持続時間にならない。CF 自体も0/1の地上霧観測ではなく、モデル雲量である。

ここから合法的に更新できるのは月・年の標本モデル CF、昼夜条件平均、支持数、地形・高度による差であり、量・濃さ・持続時間が新たに測れたことにはならない。

## 3. すでに存在する時刻付き入力

### 3.1 修正済み MCI の地点×時刻パネル

最新上流には `docs/mci_transfer/mci_transfer_corrected_results.zip` がある。run `49279061416`、code `90bf7b936c0f9c5bc29e1e5d96ffe408a336f4e1`、artifact `16748617909`。元の物理入力取得は run `49274262057`。corrected ZIP は7,002,718 bytes、SHA256 `e2332cd7c3294167bd23e781fd8973034047de6fae3552717ae4958a1c6a0372` と記録されている。

1995・2015年を開発、2005・2018年を留保した17観測地点の成果で、routine report は115,386行、既知ラベル30,422行。`panel/panel.csv.gz` は15,206行、既知4,113行、熱力学の共通支持に残る既知行は1,915、うち開発690・留保1,225である。モデル時刻は4日/月×8時刻×4年=1,536瞬間値なので、4年間連続した ERA5 系列ではない。

大気を照会する高さは **報告地点 metadata の標高**。DSM は別の地形変数として保持される。4隅のどれかで地点高度がモデル地表より低いと熱力学特徴は支持外になる。現在の山岳ラスタの DSM+0 m と同じ標高・同じ観測支持を意味しない。`cloud_liquid_kg_kg` 等の熱力学値はこの疎な地点 panel にはあるが、現在2タイルの月積算に連続した液水量が入っているわけではない。

[修正済み transfer 結果](https://github.com/zuizui0223/kiri/blob/592468b41ad80d4a08771915a8855cf431898bee/docs/MCI_THERMODYNAMIC_TRANSFER_RESULTS.md) / [実入力 provenance](https://github.com/zuizui0223/kiri/blob/592468b41ad80d4a08771915a8855cf431898bee/docs/mci_transfer/source_provenance.json) / [高度照会コード](https://github.com/zuizui0223/kiri/blob/592468b41ad80d4a08771915a8855cf431898bee/scripts/mci_station_features.py)

### 3.2 Zeppelin の独立した5–7分 scan

既存外部評価 ZIP 内の `source_inputs/zeppelin/zeppelin_scan_observations.csv.gz` を実際に読み、83,755 scan、300–420秒/scan、期間2015-11-27 08:20:13 UTC〜2018-02-05 00:01:44 UTCを確認した。`source_cloud_flag` は yes 17,521、no 66,234。観測がある日は536日、公開 scan 区間の合計は8,651.35時間で、公開期間全体の45.02%を占める。これは元データがスクリーニングした scan の支持であり、全期間の装置稼働率や全時間の真値ではない。

観測位置は78.90715°N,11.88668°E。モデル照会高度は **GCVI inlet の公開高度480 m**。facility ground 474 m、FM120推定高度475 mは別に記録される。これらを同一高度へ丸めない。水平位置も施設位置の代理で、90 m画素内の観測体積を測量したものではない。

ラベルは公開 inlet flag と平均視程1 km閾値の整合性で定義される。固定 ERA5 時刻から±10分以内で時刻だけを使って scan を対応付け、1,536予定枠中387 scan が対応、90陽性。2017主解析は384枠中197 scan・31陽性で、残り187枠は陰性でなく未知である。実物 panel の387行はすべて熱力学支持がある。

正規化 CSV は FM120 の有限・正値 bin 数を残す。元 NetCDF には粒径分布があるが、no scan 66,234行の FM120 欠損を濃度ゼロとは扱えない。量や濃さへの拡張には元分布、測定高度、粒子・水分の定義、欠測支持を改めて揃える必要がある。scan平均・最大視程から元の1秒連続状態は再構成できない。

[固定外部観測結果](https://github.com/zuizui0223/kiri/blob/592468b41ad80d4a08771915a8855cf431898bee/docs/MCI_INDEPENDENT_OBSERVATION_RESULTS.md) / [観測 DOI](https://doi.org/10.17043/zeppelin-cloud-aerosol-1) / [対応付けとラベルの実装](https://github.com/zuizui0223/kiri/blob/592468b41ad80d4a08771915a8855cf431898bee/scripts/mci_external_sample.py)

### 3.3 2025年501地点の GHCNh 年間 lattice

Physics V0.37 は全501地点（1,500 m以上180地点）の2025年ファイルを取得し、501×8,760=4,388,760行の nominal hourly lattice を保存している。元報告の時刻・視程・weather token・QC・未知理由を保持する。時刻の枠が完全であっても、全枠で観測が既知という意味ではない。

V0.37 run `49182455640` では、年間既知70%以上・10か月以上で月内既知50%以上という規則に適合する高地点は29で、必要な30に届かず hourly gate は失敗した。V0.38 の固定3時間夜間枠では54高地点・12 zones・陽性を含む28地点が適合したが、観測を見た後の別 estimand であり、元の hourly gate が成功に変わったわけではない。夜間定義は solar elevation≤−5°、元報告許容時差は±20分、reference は月1/8/15/22日以外の固定枠である。

V0.38 run `49258079147` の weather は192個の6時間間隔の疎な予定時刻である。全501地点に支持があっても、年間連続のモデル系列ではない。最小の用途は「3時間夜間の霧報告頻度」の station layer と、その coverage である。

[V0.37 実結果](https://github.com/zuizui0223/kiri/blob/f6a1a8223d6d92ce40333d9a8ec6eac91f85525c/docs/ML_V0_37_TEMPORAL_MOUNTAIN_RESULTS.md) / [artifact ID・hash付き summary](https://github.com/zuizui0223/kiri/blob/f6a1a8223d6d92ce40333d9a8ec6eac91f85525c/docs/evidence/ML_V0_37_summary.json) / [V0.38 実結果](https://github.com/zuizui0223/kiri/blob/f6a1a8223d6d92ce40333d9a8ec6eac91f85525c/docs/ML_V0_38_THREE_HOUR_RESULTS.md)

### 3.4 最新2019年 source harmonization / 高地点追加

V0.39 run `49293778128` は元520地点の台帳を保持し、metadata適格292地点をすべて取得した。legacy と documented endpoint の共通学習地点は74、高地点は7、dense陽性を含む高地点は3。単純に元の157地点モデルと性能比較して endpoint の効果とすることはできない。

続く V0.40 run `49303581044` は事前固定した48高地点をすべて取得した。21地点がラベル支持に適合し、既存7地点と合わせた潜在高地点28は閾値30未満。weather取得、特徴作成、fit、target評価は実行されていない。CI success はこの停止を含む固定実験の正常実行を示す。

この監査で実際に読んだ shard 2 の各 CSV は2019-01-01 00時〜12-31 23時の8,760枠を持つ。例えば `decoded/17095099999_2019.csv.gz` は8,577既知・23陽性・183未知、`decoded/84600099999_2019.csv.gz` は8,760すべて未知だった。後者は「霧なし」ではない。元CSVには `slot,time,fog,unknown_reason,night,sparse3h,reference3h` があり、真の報告時刻を使う run 監査に接続できる。

全48地点の compact replay は `docs/evidence/ML_V0_40_source_replay.zip`（1,975,898 bytes、SHA256 `a6c7c2dc32ae434d9264d09734fce89897a9159a8a7cd16e4127478c533ed5d7`）。decoded hourly 48系列は含むが raw PSV は含まない。元rawは4個の取得 artifact に残る。

[V0.39 結果](https://github.com/zuizui0223/kiri/blob/f6a1a8223d6d92ce40333d9a8ec6eac91f85525c/docs/ML_V0_39_SOURCE_HARMONIZATION_RESULTS.md) / [V0.40 結果](https://github.com/zuizui0223/kiri/blob/f6a1a8223d6d92ce40333d9a8ec6eac91f85525c/docs/ML_V0_40_HIGH_SOURCE_RESULTS.md) / [V0.40 実行・archive receipt](https://github.com/zuizui0223/kiri/blob/f6a1a8223d6d92ce40333d9a8ec6eac91f85525c/docs/evidence/ML_V0_40_execution.json)

### 3.5 既存の持続・遷移コードと日単位観測

ローカル [kiri/fog_persistence.py](../kiri/fog_persistence.py) は既知の隣接 nominal hourly reports、実時刻差30–90分だけを接続する。出力は陽性報告数、最初と最後の陽性報告の時間幅、両端の陰性報告による bracket、左右の censoring である。欠測をまたいで継続とせず、未知を消散とも扱わない。V0.50 は2021年240地点、既知1,152,639ラベルの既存 artifact（run `48977944829`）を用いる設計・記録である。

[V0.52](V0_52_FOG_RUN_PROBABILITY.md) にある V0.51 の AUC 0.9571/0.9559/0.9744 は、2021年留保44,711既知・204陽性での局所観測weather/再帰/前状態観測の結果。現 MCI ラスタや全世界モデルの精度ではない。k連続陽性報告の確率も、窓内の未来側 weather 観測を使用するため、前もって予測する持続時間ではない。

MeteoSwissの2地点4年、2,920 station-days の日単位霧記録も上流で取得済み。1995年 Jungfraujoch/ Saentis は公式284/289霧日がある一方、NOAA由来の陽性報告は0で、観測報告形式の欠損が大きい。日単位フラグを時間ラベルや継続時間へ分解できない。Saentisの霧記録は2017-12-30までで、2018欠測を陰性に置換できない。Luquillo直接森林観測は metadata の確認まででCSVはHTTP403、直接検証入力はこの範囲で未取得。

## 4. 既存 AUC・較正をこの製品へ流用できるか

| 評価 | 実際の支持 | 上流の結果 | 今回製品への意味 |
|---|---|---|---|
| 修正済み地域＋年留保 | 1,225行、5地域、地点標高での routine fog report | raw CF Brier0.134940 / AUC0.756792、thermo logistic Brier0.076619 / AUC0.778487 | 較正が実在する証拠。DSM+0 m 2タイルの検証値にはならない |
| Zeppelin主解析2017 | 1地点、197 scan、31陽性、GCVI480 m | raw CF Brier0.092214 / AUC0.918772、thermo Brier0.111733 / AUC0.902254 | 独立地点への評価は実行済み。ただしthermoはrawよりBrierが良くない |
| Zeppelinのthermo−raw | 同じ2017支持 | Brier差+0.019518、日cluster区間[-0.031687,+0.069593] | 優位性の確立ではない |
| V0.51 observed-weather系列 | 2021既知44,711、陽性204、局所観測入力 | 前状態観測を含む AUC0.9744 | 現MCI確率や未観測地点持続時間に流用不可 |

ここでの score は固定上流成果の引用であり、この監査が再学習・再計算した score ではない。対象地点、高度、ラベル定義、既知観測への条件づけ、地域・年の留保が異なる。AUC は順位識別であり、確率の較正や年間時間の正しさを単独で保証しない。latest MCI は final global refit / release_ready を false のままにしている。

## 5. 昼夜集計修正の影響範囲

`dd9cbd4…` → `592468b…` の集計変更（主に `7f385bf1ddad18c33234fbf6aa6a9bb955c4b8cb`）を、同じ12か月入力で独立に確認した。旧 core SHA256 は `327d3d770f67fe281bbc8c33ba686b1683b73718950e9077d6970a0f22f28464`、最新 core は `a3cde60ecfb5190bbf67c8d1756a4f0afbaac517d0cb7542d5cfa74eca3c0153`。

`f_all,f_dry,h_all,h_dry,below,n_all` は新旧で完全一致した。今回200列に昼または夜のゼロ標本月は0なので、極域のpooled欠損修正の影響もない。**all-sample年・月 CF、dry CF、最低層代用率、それらと地形だけから計算する指標は変わらない。影響するのは年昼CF・年夜CF・夜−昼差の3指標。** 元月積算から再計算可能で、再取得は不要。

旧版は月日数だけで月条件平均を平均していた。最新上流は月日数×昼夜shareを使う。ただし条件平均とshareを別々に空間補間して掛けるため、joint massを空間補間する操作との非可換性が残る。以下は **最新上流を文字通り実行した比較** で、今回最終v2値ではない。

| タイル・山岳部分 | 旧昼 → literal upstream昼 | 旧夜 → literal upstream夜 | 旧夜−昼 → literal upstream夜−昼 |
|---|---:|---:|---:|
| N38E138 | 0.028839781 → 0.028638024 | 0.028760447 → 0.027153382 | −0.000079334 → −0.001484642 |
| N30E130 | 0.082635916 → 0.083577796 | 0.081352131 → 0.080618203 | −0.001283784 → −0.002959592 |

今回の最終 v2 は、native列で `s_all[d,z]/N_total` と `n_all[d]/N_total` を作り、同じ空間重み・高さ支持で補間し、月日数で積算した後に比を取る。これで昼夜shareによる再結合がpooled CFを再現する。最終数値と再現誤差は [N38E138監査](MOUNTAIN_VIEWER_V2_VERIFICATION.json) / [N30E130監査](MOUNTAIN_VIEWER_V2_VERIFICATION.json) を正とする。

[新 module](../kiri/mci_diel_products.py) と [再集計 script](../scripts/correct_mci_diel_product.py) を read-only review した。共通の正重み4隅・12か月完全支持、`n_above`による垂直欠損、元入力hash照合、元pooled CF再現gateを確認し、今回2タイルへのblocking issueは見つからなかった。将来、年間片側stratumがゼロになる極域へ適用する際はdiagnostic側の`NaN×0`処理を追加確認する必要がある。現2タイルにこの条件はない。新しいshareも疎な予定標本の比であり、経過時間の割合や地上霧確率ではない。

## 6. 次に実装できる最小の時間指標

1. **観測点の固定時刻霧報告頻度。** `N_positive/N_known` と同時に `N_expected,N_known,N_positive,unknown_fraction`、UTC時刻規則、night定義、元時刻許容差、decoder版、地点高度を保存する。既存 V0.38 / V0.40 reference CSV が最短入力である。未知ラベルが任意の0/1を取り得る bounds は `[N_positive/N_expected,(N_positive+N_unknown)/N_expected]`。これは物理的霧の信頼区間ではない。
2. **報告の連続性。** full nominal lattice と実報告時刻から、隣接陽性報告数、最初−最後の時間幅、両端の未知・陰性を保存する。既存 hourly関数は30–90分の接続定義なので、そのまま3時間格子へ使わない。3時間格子にはcadenceに対応した接続規則が必要である。
3. **現在2タイルの時間化に必要な追加入力。** 所望のDSM/樹冠高度で、予定した各時刻のCFまたは較正状態を順序付きで保持する。全予定枠・欠測・垂直支持を残し、イベント閾値とcadenceを決め、物理的持続時間を評価できる独立した同地点観測に接続する。月積算だけからその入力は復元しない。

量・濃さを扱うにはCF以外の液水・粒子・視程等の対象量が必要。疎な上流熱力学panelに液水混合比があることと、現在の90 m出力に検証済みの濃度・付着量があることは異なる。現段階では観測点の実時間指標と山岳モデルCFを、それぞれの高度・支持・単位を明記して並べるところまでが証拠に即している。

## 7. 記述と実行の取り違えを防ぐ点

- 古いPhase C文書のscoreは後のweather欠損コード99修正を反映しない。同じ物理値を保持した修正済みtransferを優先する。
- Zeppelin `sample/summary.json` の `external_model_evaluation_executed=false` はsampler段階の記述。ZIPの `evaluation/` と後続runには実際の外部予測・評価がある。
- V0.40の `fit_ids` / `augmented_fit` はweather支持を仮定した潜在集合で、学習済み集合ではない。7jobs成功、5後続jobs skipped、モデル0・新target予測0である。
- EarthEnv12月＋CHELSA4年×12月の60 raster、17地点・1,020値の取得は最新上流で完了しているが、精度比較完了とは書かれていない。古い文書の「未取得」はこの後続取得より前の状態である。
- 完全なnominal hourly CSVは欠測を含む台帳である。欠測を陰性として分母へ入れたり、隣接報告間を物理的連続霧で埋めたりしない。
