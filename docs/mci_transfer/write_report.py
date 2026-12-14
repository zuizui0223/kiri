"""Write the Japanese result report from the archived corrected CI tables."""
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / 'docs/mci_transfer'
metrics = pd.read_csv(D/'region_balanced_metrics.csv', dtype={'period': str})
regions = pd.read_csv(D/'region_metrics.csv', dtype={'period': str})
pairs = pd.read_csv(D/'pairwise_region_balanced_metrics.csv', dtype={'period': str})
summary = json.loads((D/'transfer_summary.json').read_text())
audit = json.loads((D/'audit_summary.json').read_text())
relabel = json.loads((D/'relabel_audit.json').read_text())
assert audit['status'] == 'verified_saved_transfer_artifacts'
assert audit['all_five_prediction_masks_identical']
assert summary['protocol_sha256'] == 'c702053640a1f2ae97b7474c485621fbbe63d47bf8446528746e76004fb59171'
assert relabel['physical_features_preserved_verbatim'] and not summary['release_ready']
NAMES = {'raw_cf':'ERA5雲量そのまま', 'train_prevalence':'学習資料の陽性率だけ',
         'logistic_height':'高さ・季節・昼夜のロジスティック補正',
         'logistic_thermo':'熱力学変数を追加したロジスティック補正',
         'hgb_thermo':'熱力学変数を使う勾配ブースティング'}
ORDER = list(NAMES)

def select(view='region_temporal', period='all'):
    return metrics.loc[metrics.view.eq(view) & metrics.period.eq(period)].set_index('model').loc[ORDER]

def table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |', '| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(map(str,row))+' |' for row in rows])

pool = select()
height, thermal, raw, hgb = [pool.loc[k] for k in ['logistic_height','logistic_thermo','raw_cf','hgb_thermo']]
contrast = pairs.loc[pairs.view.eq('region_temporal') & pairs.period.eq('all') &
                     pairs.model_a.eq('logistic_height') & pairs.model_b.eq('logistic_thermo')].iloc[0]
primary_table = table(['候補','Brier ↓','ROC AUC ↑','AP ↑','月・昼夜頻度MAE ↓'],
    [[NAMES[m],f'{r.brier:.6f}',f'{r.roc_auc:.6f}',f'{r.pr_auc:.6f}',f'{r.station_month_diel_mae:.6f}']
     for m,r in pool.iterrows()])
yearly = table(['候補','2005年 Brier','2018年 Brier'],
    [[NAMES[m],f'{select(period="2005").loc[m].brier:.6f}',f'{select(period="2018").loc[m].brier:.6f}'] for m in ORDER])
r = regions.loc[regions.view.eq('region_temporal') & regions.period.eq('all')]
rp = r.pivot(index='region', columns='model', values='brier')
rd = r.loc[r.model.eq('logistic_thermo')].set_index('region')
region_table = table(['地域','記録数','陽性数','高さ補正','熱力学ロジスティック','ブースティング'],
    [[region,int(rd.loc[region].n_scored),int(rd.loc[region].n_positive),
      f'{rp.loc[region,"logistic_height"]:.6f}',f'{rp.loc[region,"logistic_thermo"]:.6f}',
      f'{rp.loc[region,"hgb_thermo"]:.6f}'] for region in rp.index])
secondary = select('known_station_temporal')
secondary_table = table(['候補','Brier','ROC AUC'],
    [[NAMES[m],f'{v.brier:.6f}',f'{v.roc_auc:.6f}'] for m,v in secondary.iterrows()])
bounds = pd.read_csv(D/'audit_full_calendar_bounds.csv',dtype={'year':str})
b = bounds.loc[bounds.scope.eq('metadata_period_overlap_only') & bounds.region.eq('ALL') & bounds.year.eq('all')].iloc[0]
text = f'''# MCI：熱力学補正の地域・年代移転検証

更新日：2026年12月14日（日本時間）。**開発段階の検証結果であり、全球MCI製品の公開判定は false のままです。**

[仕様・凍結した実験計画](MCI_THERMODYNAMIC_TRANSFER.md) ／ [実行・出典の台帳](mci_transfer/run_manifest.json) ／ [計算結果一式 ZIP](mci_transfer/mci_transfer_corrected_results.zip)

## 1. 今回わかったこと

**未学習の地域と年を同時に外した比較で、熱力学変数の追加による確率予測の改善を確認しました。**
5地域・1,225記録に対して、地域を同じ重みで平均した Brier は、高さ補正の {height.brier:.6f} から熱力学ロジスティック補正の {thermal.brier:.6f} へ、**{100*(1-thermal.brier/height.brier):.2f}%低下**しました。同じ記録で、ERA5の鉛直雲量を観測標高へ補間した未較正値（以下「ERA5雲量そのまま」）と比べると **{100*(1-thermal.brier/raw.brier):.2f}%低下**です。

この結論は、ERA5の地表より高く、視程・天気の両方から判定できた観測所の記録に限られます。全時間の森林雲中頻度、90 mの実効精度、霧水量、30年平年値を実証したものではありません。

勾配ブースティングも高さ補正より平均 Brier は低くなりましたが、熱力学ロジスティック補正を一貫して上回りませんでした。複雑なモデルへの置き換えを、この結果だけで製品仕様として確定していません。

## 2. 比較の組み方

- 開発年は **1995・2015年**、検証専用年は **2005・2018年**。検証専用年（2005・2018年）の観測を取得する前に固定した設定を維持しました。
- 主比較では、検証する地域を開発年の学習からも丸ごと外しました。ブースティングの設定選択は、残った開発資料の地域分割だけで行いました。
- 5候補すべてで学習・採点に使う記録を一致させました。観測所IDや観測所で測った湿度は予測変数に使っていません。
- 高さ補正は雲量、ERA5地表からの高さ、季節、昼夜を使用。熱力学補正では気温、水面基準の相対湿度と飽和不足、雲水・雲氷量、気圧座標の鉛直速度を加えました。風上度の追加効果を再検証した実験ではありません。
- 各年の固定された4日/月×8時刻/日、合計 **1,536時刻**。日付は既存の回転規則を使い、結果に合わせて選び直していません。
- 2005年は開発年の間にある未使用年です。2018年は両開発年より後ですが、2つの離散年による検証であり、連続30年間の安定性とは区別します。

凍結プロトコルの SHA256 は {summary['protocol_sha256']} です。

## 3. 実データと対象範囲

| 段階 | 件数 |
|---|---:|
| メタデータから事前選定した観測所 | 20 |
| routine記録が得られた観測所 | 17 |
| 計画した観測所×年 | 80 |
| 取得できた観測所×年 | 60 |
| 取得失敗・未発見 | 7 |
| 固定した履歴期間の外 | 13 |
| 全暦の3時間目標に対応した routine 記録 | 115,386 |
| そのうちラベル判定可能 | 30,422 |
| ERA5を付けた固定抽出パネル | 15,206 |
| パネル内でラベル判定可能 | 4,113 |
| 地表条件と熱力学変数がそろうパネル行 | 7,513 |
| 全候補共通で使える既知ラベル | 1,915 |
| 共通支持内の開発年／検証年 | 690／1,225 |

熱力学変数は、補間に寄与するERA5格子のいずれかで観測標高がモデル地表より低ければ欠測にしました。地中へ外挿して値を作っていません。これにより既知4,113記録の **2,198記録（53.44%）**が比較対象から外れました。追加の気温・湿度等の欠損による除外はありません。

陽性はパネル全体394件中362件が共通支持に残っており、陰性と陽性が同じ割合で残るわけではありません。この選択後の成績を、全ての中腹・谷・山岳域へ拡張できません。

**台湾は固定した観測所履歴に検証年の入力がなく、ロッキー山脈は地表条件により全3観測所が採点対象外です。** 台湾の代替観測所を後から追加して成績を埋めていません。主比較の最終対象はアルプス、アンデス、アパラチア、ヒマラヤ、テネリフェの5地域・8観測所です。

## 4. 主比較：地域と年の両方を外した予測

{primary_table}

出典：[地域を等重みで平均した成績](mci_transfer/region_balanced_metrics.csv)。全候補の採点数は同じ1,225です。Brierは確率と0/1ラベルの二乗誤差で、小さいほどよい指標です。AUCとAPは大きいほどよく、APは保存列名 pr_auc に入っている average precision です。月・昼夜頻度MAEは、各地域内の観測所×月×昼夜ごとの条件付き頻度誤差を平均したものです。全暦MCIの誤差ではありません。

熱力学ロジスティック補正は、高さ補正に対して **5/5地域で Brier を改善**しました。地域単位2,000回の再標本化による差の2.5–97.5パーセンタイル範囲は、{contrast.brier_difference_region_bootstrap_lower:.6f}〜{contrast.brier_difference_region_bootstrap_upper:.6f}です。5地域の探索的な範囲であり、各時刻を独立とした精密な信頼区間や全球の不確実性ではありません。

ROC AUCは高さ補正の {height.roc_auc:.3f} から {thermal.roc_auc:.3f} へ上がりました。一方、APはERA5雲量そのままの {raw.pr_auc:.3f} より熱力学補正の {thermal.pr_auc:.3f} が低く、**全ての判別指標が改善したわけではありません**。

月・昼夜の頻度MAEは {100*height.station_month_diel_mae:.2f} から {100*thermal.station_month_diel_mae:.2f} パーセントポイントへ低下しました。ブースティングの同指標は {100*hgb.station_month_diel_mae:.2f} ポイントで、高さ補正からほぼ変わりません。

### 年を分けた比較

{yearly}

2005年は **4地域・436記録、陽性92件**、2018年は **5地域・789記録、陽性99件**です。2005年のAUC/APは、アンデスの16記録が全て陰性なので3地域のみで定義されます。2018年と両年をまとめた表では5地域で定義されます。両年をまとめた地域平均は、2つの年平均をそのまま平均した値ではありません。

2005年だけを見ると、熱力学ロジスティック補正は高さ補正より Brier が悪化しました。特にテネリフェは **5記録・陽性1件**しかなく、{select(period='2005').loc['logistic_height'].brier:.6f}→{select(period='2005').loc['logistic_thermo'].brier:.6f}という地域平均の変化を、安定した一般則とは解釈できません。テネリフェ自体の Brier は0.024090→0.120415です。この少数例を結果から除外していません。2018年では5/5地域で高さ補正より改善しました。

### 地域ごとの Brier

{region_table}

出典：[地域別の全成績](mci_transfer/region_metrics.csv)。アンデス182記録は、ERA5地表からの高さがその外側分割の学習範囲より低い外挿に該当します。保存した外挿フラグを無視せず、この地域の成功を全面的な適用範囲の保証に使いません。ブースティングが高さ補正を上回るのは、両年合算で2/5地域です。

![地域と年を外したBrier比較](mci_transfer/heldout_brier.png)

## 5. 副比較：学習で見た観測所の別年

{secondary_table}

この副比較は開発年に学習支持のある観測所だけを使うため **1,221記録**です。熱力学補正のAUCは {secondary.loc['logistic_thermo'].roc_auc:.3f} ですが、未知地域への主比較のAUCと混ぜません。主比較に含まれる2018年の4記録は、観測所自体の開発年に既知ラベルの学習支持がないため副比較から除かれています。

## 6. 途中で直した問題と、同一性の検証

[NOAA ISDの公式コード表](https://www.ncei.noaa.gov/pub/data/noaa/isd-format-document.pdf)に基づき、有効な天気コード99を欠測扱いしていた点と、AW表の未定義コードを受理していた点を直しました。地域・年ごとに都合よく天気の意味を変えず、QC条件と霧判定の基準は維持しました。

全routine記録では201件の天気由来項目が変わり、ラベル値は20件（陰性→不明19件、不明→陰性1件）が変化しました。陽性2,952件は不変です。モデル用固定パネルでは、Jungfraujochの1995年9月28日12 UTC、AW36の1件だけが陰性から不明へ変わりました。

ERA5特徴量を再計算する代わりに、全報告のキー・時刻・位置・標高・生の天気・視程・原データのハッシュが同じであることを確認して再利用しました。**物理特徴量のCSV値は文字列として完全保持**しています。天気コードの表記揺れと意味上の修正は別計数し、1,164行というannotation変更数を1,164ラベル変更と数えていません。意味上の天気修正は固定パネル24行、正解ラベル変更は1行です。

補正後の再実行は原CIの依存ライブラリを固定して行いました。ローカル環境のブースティング結果にはバージョン差が出たため、この報告は原CIと同じ環境で完走した**補正後CIの数値だけ**を採用しています。

同じ環境同士で比較すると、コード修正による主評価Brierの変化は熱力学ロジスティックで−0.000041、ブースティングで+0.000032でした。2005・2018年の評価ラベルは変わっていません。HGBでは8学習分割中3つで内側検証が選ぶ設定が変わりましたが、固定した4設定の範囲内です。[修正前後の比較](mci_transfer/parser_correction_effect.json)を保存しています。

独立した再計算処理が、8つの外側適合、168の内側候補分割、保存した予測・指標・地域単位の再標本化を照合しました。学習への検証年・検証地域の混入はなく、5候補の採点マスクは一致しました。[監査結果](mci_transfer/audit_summary.json)と[天気報告制度の監査](mci_transfer/observation_regimes.md)を保存しています。

## 7. 全時間MCIとして未確定の部分

**欠測と観測制度の偏り。** 履歴上の観測期間内に限っても、全暦3時間目標195,640枠のうちラベルを判断できるのは30,422枠（{100*b.known_label_fraction:.2f}%）です。不明・未観測を全て陰性／全て陽性とした、記録代理ラベルの最悪範囲は {100*b.full_calendar_lower_bound:.2f}%〜{100*b.full_calendar_upper_bound:.2f}%です。これはMCIの推定値や信頼区間ではなく、現在の観測だけでは全時間の頻度が決まらないことを示します。

アルプスでは1995年のAW欄と後年のMW欄が切り替わり、1995年の陽性ゼロを雲がなかった証拠にはできません。天気形式の修正だけでは歴史的な報告内容を復元できません。

**90 mの地形効果。** GLO-90の点登録を踏まえて隣接タイルを結合し、偽の境界欠測を修正しました。17観測所で地形特徴量を計算できましたが、これは風上・風下の予測精度を実証した結果ではありません。観測所の位置履歴、計器・気圧計の標高、DSMとの差は別途残っています。現在の公式位置を、過去30年の位置として自動置換していません。[観測所の履歴・出典監査](MCI_OBSERVATION_SOURCE_AUDIT.md)を参照してください。

**直接の森林雲中観測。** [USGS Luquillo公開資料](https://doi.org/10.5066/P9UQCN4T)の所在は確認できましたが、この実行では実観測表を取得できておらず、独立した森林雲中検証は0件です。カタログに記載された観測の存在を、取得・検証済みデータとして数えていません。

**外部製品比較と生態学的レイヤー。** EarthEnv・CHELSAとの期間・昼夜・地点を一致させた比較と、MODISの空間特徴を加えた試験は未実施です。雨のない雲中時間は霧水の量を意味せず、年代間の雲中頻度差だけから雲底上昇も推定できません。今回の離散標本から連続した霧の持続時間を算出していません。

## 8. 判断と再現用ファイル

今回支持されたのは、**観測が判定可能で大気側の条件がそろう範囲では、熱力学を用いた比較的単純な補正が、未使用の地域・年にも確率予測の追加利得を持つ**ことです。複雑化の優位、全時間の絶対頻度、90 mの斜面差までは支持していません。

全球の1991–2020年処理と製品COG公開はまだ進める根拠がそろっていません。次の判断材料は、直接雲中観測の取得、履歴が確認できる観測所と風上・風下の対照、欠測を含む頻度の検証、外部製品の同条件比較です。保存した比較モデルを、検証年の結果に合わせて再調整していません。新しいモデル・プロトコルを試す場合は、今回の2005/2018年を既に見た開発資料として扱う必要があります。

| 記録 | 実体 |
|---|---|
| 元の物理特徴量のCI | [49274262057：20/20ジョブ成功](https://github.com/zuizui0223/kiri/actions/runs/49274262057) |
| 仕様修正後のCI | [49279061416：2/2ジョブ成功、351テスト成功](https://github.com/zuizui0223/kiri/actions/runs/49279061416) |
| 実行コード | [90bf7b936c0f9c5bc29e1e5d96ffe408a336f4e1](https://github.com/zuizui0223/kiri/commit/90bf7b936c0f9c5bc29e1e5d96ffe408a336f4e1) |
| 完全な補正後CI成果物 | [mci_transfer_corrected_results.zip](mci_transfer/mci_transfer_corrected_results.zip) |
| 結果ZIPのSHA256 | e2332cd7c3294167bd23e781fd8973034047de6fae3552717ae4958a1c6a0372 |
| 含まれるもの | 全routine観測表・取得台帳・coverage、固定パネル、全予測、分割・設定選択の記録、指標、外挿・欠測・再ラベル監査、原特徴量の出典、実行環境 |

ZIPを展開後、保存された panel/panel.csv.gz と transfer/protocol.json に対して scripts/mci_transfer.py を実行すれば、原データを再取得せずモデル比較を再現できます。依存バージョンは environment.txt、保存値の再検査は docs/mci_transfer/audit_results.py、図の再生成は docs/mci_transfer/render_results.py です。生の60観測所年CSVは元のCI artifact側にあり、このZIP内には選択された115,386 routine報告の原天気・視程文字列と取得元URL・ハッシュを保存しています。
'''
(ROOT/'docs/MCI_THERMODYNAMIC_TRANSFER_RESULTS.md').write_text(text)
print('Wrote report from corrected CI tables:', len(text), 'characters')
