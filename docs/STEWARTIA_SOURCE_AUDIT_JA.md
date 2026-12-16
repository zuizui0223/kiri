# ナツツバキ属3種の資料監査 2026-12-16

[事前計画](STEWARTIA_MCI_JA.md)の実施可能性を調べた。今回は反復調査を通して一度でも記録された区の上限を数えた。最新の適格調査だけに絞る主解析には進んでいない。

## 毎木調査

国立環境研究所 [Forest monitoring data of 45 plots over the Japanese archipelago](https://doi.org/10.15468/ag72vk) を加工。開始・終了とも1991–2020年に入るイベントを locationID でまとめた。期間中の3種の記録は386行、独立した区画IDは7。区画間の空間的独立性は未確認。38区の未記録にはサイズ閾値や調査努力の影響があり得る。

唯一の2種記録区PL40では、ヒコサンヒメシャラは2000年度の1行だけで2019年度には記録されていない。同区の対象3行は個体IDがなく、個体または群の記録という注記がある。個体数には換算しない。九州本土のPL44とPL45はともに宮崎で、PL45にヒメシャラが記録された。屋久島は調査区なし。

## 標本

[GBIF occurrence search](https://api.gbif.org/v1/occurrence/search) で国内、座標あり、保存標本に限定。種キーは順に5528315、5528333、5528305。全国915件中、位置不確実性に正値があるのは78件、1 km以下は16件、さらに採集年を1991–2020年とすると9件。未記載を0 mに置き換えない。自生判定前、重複採集を含み得る照合候補。九州本土と屋久島の判定はNatural Earth 1:10mの日本の島ポリゴンによる。全国計には他島と海岸線外の国内指定記録も含む。

## 判断

現資料では九州本土の主比較が成立せず、全国でも種別傾きと空間保留の検証には不足する。MCI効果の正負は未判定。次候補は[林野庁の森林生態系多様性基礎調査](https://www.rinya.maff.go.jp/j/keikaku/tayouseichousa/)の研究者等向けデータ。申請後に位置の丸め、希少種の非掲載、再測ID、人工林区分を先に点検する。公開版で種が伏せられる場合は未記録を0にしない。

## 再現

[集計スクリプト](../scripts/stewartia_source_audit.py)を空の非公開作業ディレクトリで実行。GBIFは動的検索のため再取得時に変動する。正式解析では引用用のダウンロードDOIを取得する。3桁はナツツバキ、ヒメシャラ、ヒコサンヒメシャラの順。JPは全国計に相当する。

```text
NIES plots, any detection within period
JP 45 {'0 0 0': 38, '0 0 1': 0, '0 1 0': 3, '0 1 1': 1, '1 0 0': 3, '1 0 1': 0, '1 1 0': 0, '1 1 1': 0}
Kyushu 2 {'0 0 0': 1, '0 0 1': 0, '0 1 0': 1, '0 1 1': 0, '1 0 0': 0, '1 0 1': 0, '1 1 0': 0, '1 1 1': 0}
Yakushima 0 {'0 0 0': 0, '0 0 1': 0, '0 1 0': 0, '0 1 1': 0, '1 0 0': 0, '1 0 1': 0, '1 1 0': 0, '1 1 1': 0}
PL19 other 100
PL33 other 100
PL35 other 100
PL40 other 011
PL42 other 010
PL43 other 010
PL44 Kyushu 000
PL45 Kyushu 010
occurrences {'pseudocamellia': 65, 'monadelpha': 320, 'serrata': 1} flagged {('PL40', 'monadelpha'): 2, ('PL40', 'serrata'): 1}
GBIF species region rows distinctXY dated1991_2020 knownUncertainty le1km datedAndLe1km
pseudocamellia JP 432 334 179 49 5 1
pseudocamellia Kyushu 8 5 0 0 0 0
pseudocamellia Yakushima 0 0 0 0 0 0
monadelpha JP 304 210 137 16 5 4
monadelpha Kyushu 20 19 12 0 0 0
monadelpha Yakushima 14 10 6 1 0 0
serrata JP 179 94 39 13 6 4
serrata Kyushu 6 2 0 4 0 0
serrata Yakushima 0 0 0 0 0 0
```
