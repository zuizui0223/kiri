# ナツツバキ属3種のGBIF全件集計（2026-12-16）

[標本限定の監査](STEWARTIA_SOURCE_AUDIT_JA.md)を拡張。GBIF occurrence/search の taxon_key だけを指定し、国・時期・座標・記録種別を制限せず19ページを取得。5,160件のキーはすべて一意。国内はcountryCode=JPの2,705件で、座標なし796件も残した。保存標本1,684件のうち座標あり915件が前回の対象。なお現地での同一個体・採集の重複はGBIFキーでは解消できない。

|種|世界|国内|国内座標あり|九州本土に座標|屋久島に座標|国内で位置不確実性10 km以下の候補|同・九州本土|
|---|---:|---:|---:|---:|---:|---:|---:|
|ナツツバキ|3461|1287|834|20|0|121|3|
|ヒメシャラ|1257|1114|864|172|20|90|14|
|ヒコサンヒメシャラ|442|304|211|14|0|23|5|

九州本土・屋久島は公表座標とNatural Earth島ポリゴンの交差。県・国の代表点も含むため採集地の確定には使えない。九州本土のヒメシャラ172件には[国立環境研究所](https://doi.org/10.15468/ag72vk)の100件と化石1件が含まれる。植栽は未判別。

## どの比較が可能か

[環境省第2・3回植生調査](https://doi.org/10.15468/nuj587)に由来する国内339行は230イベントにまとまる。日付と座標のイベント内不一致は0。種別イベント数は表の順に98、127、16。ナツツバキとヒメシャラが同時に記録されたのは5イベント、ナツツバキとヒコサンヒメシャラは2、ヒメシャラとヒコサンヒメシャラは4、3種同時は0。対象3種のいずれかが載ったイベントだけなので全調査区を分母とする出現率は計算できない。公表座標の一般化があり、10 km以下で残るのは種別に43、42、4イベント。過去の調査であり、平年値期間の主解析と分ける。

国内の現生候補で主2種が記録された50 km格子は標本限定27から全資料34に増加し、九州本土では3から6に増加。位置不確実性を明記した10 km以下の記録に限ると国内11、九州本土2。3種がそろうのは国内5、九州本土1。事前計画の位置1 km以下かつ1991–2020年では主2種の共通格子は国内1、九州本土0。格子の一致は同所生育を意味しない。広域探索と本検定を分け、MCIの効果は保留する。

## 再現

[スクリプト](../scripts/stewartia_gbif_all.py)を非公開の空ディレクトリで実行すると全ページと全件CSVをローカルに保存する。動的APIの取得結果は変わり得る。座標入りファイルはGitに加えない。論文利用時はダウンロードDOIを取得する。

以下の種別行は総数、座標あり、現生候補、候補の異なる座標数、位置不確実性1 km以下、さらに1991–2020年、全件の記録種別内訳。現生候補は検出記録から生体標本・化石、一部の位置異常と明示的な導入等を除いた暫定集合。格子行は地域、条件、格子幅km（EPSG:6933）、各種格子数3列、共通格子数（12、13、23、123）。位置条件は正の既知値のみ。survey 行は対象行数、同順のイベント数、合計イベント数。末尾10km行は地域、種キー、候補数、異なる座標数、第2・3回のイベント数。

```text
{5528315: 3461, 5528333: 1257, 5528305: 442}
global pseudocamellia 3461 1595 1579 1129 59 15 {'HUMAN_OBSERVATION': 1032, 'PRESERVED_SPECIMEN': 2294, 'MATERIAL_SAMPLE': 40, 'LIVING_SPECIMEN': 81, 'FOSSIL_SPECIMEN': 5, 'OCCURRENCE': 4, 'MACHINE_OBSERVATION': 2, 'MATERIAL_CITATION': 3}
global monadelpha 1257 888 885 315 35 13 {'HUMAN_OBSERVATION': 574, 'PRESERVED_SPECIMEN': 635, 'MATERIAL_SAMPLE': 12, 'LIVING_SPECIMEN': 27, 'FOSSIL_SPECIMEN': 2, 'OCCURRENCE': 5, 'MATERIAL_CITATION': 2}
global serrata 442 251 242 127 41 10 {'HUMAN_OBSERVATION': 65, 'PRESERVED_SPECIMEN': 341, 'LIVING_SPECIMEN': 28, 'MATERIAL_SAMPLE': 5, 'OCCURRENCE': 1, 'MATERIAL_CITATION': 2}
Japan pseudocamellia 1287 834 828 539 20 2 {'HUMAN_OBSERVATION': 388, 'PRESERVED_SPECIMEN': 876, 'MATERIAL_SAMPLE': 9, 'LIVING_SPECIMEN': 10, 'FOSSIL_SPECIMEN': 4}
Japan monadelpha 1114 864 863 303 19 9 {'HUMAN_OBSERVATION': 560, 'PRESERVED_SPECIMEN': 542, 'MATERIAL_SAMPLE': 6, 'LIVING_SPECIMEN': 4, 'FOSSIL_SPECIMEN': 2}
Japan serrata 304 211 208 108 11 8 {'HUMAN_OBSERVATION': 33, 'PRESERVED_SPECIMEN': 266, 'MATERIAL_SAMPLE': 1, 'LIVING_SPECIMEN': 4}
Japan all 25 169 89 34 42 25 25 19
Japan all 50 90 51 22 34 18 17 15
Japan all 100 37 29 13 19 12 12 11
Japan specimen 25 128 67 29 25 19 20 12
Japan specimen 50 75 43 17 27 13 12 10
Japan specimen 100 34 25 11 18 11 9 9
Japan 10km 25 54 35 11 9 5 7 3
Japan 10km 50 36 28 7 11 5 6 5
Japan 10km 100 22 20 6 10 5 5 5
Japan 1km 25 16 12 5 2 2 1 0
Japan 1km 50 14 11 3 3 2 1 0
Japan 1km 100 11 8 3 4 2 2 1
Japan period1km 25 2 6 4 1 0 1 0
Japan period1km 50 2 6 3 1 0 1 0
Japan period1km 100 2 5 3 1 1 2 1
Kyushu pseudocamellia 20 20 20 13 1 0 {'HUMAN_OBSERVATION': 12, 'PRESERVED_SPECIMEN': 8}
Kyushu monadelpha 172 172 171 42 1 0 {'HUMAN_OBSERVATION': 148, 'PRESERVED_SPECIMEN': 20, 'MATERIAL_SAMPLE': 3, 'FOSSIL_SPECIMEN': 1}
Kyushu serrata 14 14 14 5 0 0 {'HUMAN_OBSERVATION': 8, 'PRESERVED_SPECIMEN': 6}
Kyushu all 25 11 18 5 5 2 2 2
Kyushu all 50 7 11 5 6 2 3 2
Kyushu all 100 3 6 4 3 3 4 3
Kyushu specimen 25 5 10 2 2 0 0 0
Kyushu specimen 50 4 5 2 3 0 0 0
Kyushu specimen 100 3 2 2 2 2 1 1
Kyushu 10km 25 3 4 2 2 1 1 1
Kyushu 10km 50 2 4 2 2 1 1 1
Kyushu 10km 100 2 3 2 2 1 1 1
Kyushu 1km 25 1 1 0 0 0 0 0
Kyushu 1km 50 1 1 0 1 0 0 0
Kyushu 1km 100 1 1 0 1 0 0 0
Kyushu period1km 25 0 0 0 0 0 0 0
Kyushu period1km 50 0 0 0 0 0 0 0
Kyushu period1km 100 0 0 0 0 0 0 0
Yakushima pseudocamellia 0 0 0 0 0 0 {}
Yakushima monadelpha 20 20 20 14 2 1 {'HUMAN_OBSERVATION': 5, 'PRESERVED_SPECIMEN': 14, 'MATERIAL_SAMPLE': 1}
Yakushima serrata 0 0 0 0 0 0 {}
Yakushima all 25 0 3 0 0 0 0 0
Yakushima all 50 0 3 0 0 0 0 0
Yakushima all 100 0 3 0 0 0 0 0
Yakushima specimen 25 0 3 0 0 0 0 0
Yakushima specimen 50 0 3 0 0 0 0 0
Yakushima specimen 100 0 3 0 0 0 0 0
Yakushima 10km 25 0 3 0 0 0 0 0
Yakushima 10km 50 0 3 0 0 0 0 0
Yakushima 10km 100 0 3 0 0 0 0 0
Yakushima 1km 25 0 1 0 0 0 0 0
Yakushima 1km 50 0 1 0 0 0 0 0
Yakushima 1km 100 0 1 0 0 0 0 0
Yakushima period1km 25 0 1 0 0 0 0 0
Yakushima period1km 50 0 1 0 0 0 0 0
Yakushima period1km 100 0 1 0 0 0 0 0
JP status Counter({'DETECTED': 2705}) Counter({None: 2698, 'native': 7})
unique GBIF keys SHA256 874ecae2f9b7e6ab3ec8d1f1d710b1031f16866829ddd512246e284339406315
pseudocamellia [('ddc02a7f-f5f1-4477-a23a-bc430a919d96', 7), ('d1d4931c-ba3a-4ebe-9e64-0b544d0d3271', 7), ('50c9509d-22c7-4a22-a47d-8c48425ef4a7', 3)] [('BDCJ', 9), ('NAC', 7), ('iNaturalist', 3), ('URO', 1)]
monadelpha [('b471e8c8-237a-4444-b2ef-0d5ba1903ead', 100), ('d1d4931c-ba3a-4ebe-9e64-0b544d0d3271', 36), ('5e610094-df1e-4073-85cb-260091509e1e', 11)] [('NIES', 100), ('BDCJ', 47), (None, 5), ('HYO', 4)]
serrata [('d1d4931c-ba3a-4ebe-9e64-0b544d0d3271', 8), ('848f7570-f762-11e1-a439-00145eb45e9a', 6)] [('BDCJ', 8), ('TNS', 6)]
survey Japan 339 98 127 16 5 2 4 0 230
Japan 5528315 survey rows 133 eventIDs 133 geo 133 uncertainty Counter({7071.0: 56, 2035218.0: 36, 98609.0: 11, 111208.0: 7, 101843.0: 5, 85649.0: 4, 126413.0: 3, 82820.0: 2, 104789.0: 2, 88763.0: 1, 141982.0: 1, 65706.0: 1, 110027.0: 1, 135568.0: 1, 223979.0: 1, 107306.0: 1})
Japan 5528333 survey rows 184 eventIDs 184 geo 184 uncertainty Counter({7071.0: 59, 2035218.0: 59, 101843.0: 19, 88763.0: 14, 106082.0: 10, 66175.0: 9, 122372.0: 5, 92348.0: 4, 73687.0: 2, 63567.0: 1, 110027.0: 1, 223555.0: 1})
Japan 5528305 survey rows 22 eventIDs 22 geo 22 uncertainty Counter({2035218.0: 10, 7071.0: 5, 77113.0: 4, 101843.0: 3})
survey Kyushu 51 5 24 6 0 2 0 0 33
Kyushu 5528315 survey rows 7 eventIDs 7 geo 7 uncertainty Counter({101843.0: 5, 7071.0: 2})
Kyushu 5528333 survey rows 36 eventIDs 36 geo 36 uncertainty Counter({101843.0: 19, 7071.0: 13, 73687.0: 2, 63567.0: 1, 223555.0: 1})
Kyushu 5528305 survey rows 8 eventIDs 8 geo 8 uncertainty Counter({77113.0: 4, 101843.0: 3, 7071.0: 1})
survey Yakushima 3 0 3 0 0 0 0 0 3
Yakushima 5528315 survey rows 0 eventIDs 0 geo 0 uncertainty Counter()
Yakushima 5528333 survey rows 3 eventIDs 3 geo 3 uncertainty Counter({7071.0: 3})
Yakushima 5528305 survey rows 0 eventIDs 0 geo 0 uncertainty Counter()
10km Japan 5528315 121 87 43
10km Japan 5528333 90 58 42
10km Japan 5528305 23 18 4
10km Kyushu 5528315 3 3 2
10km Kyushu 5528333 14 7 10
10km Kyushu 5528305 5 2 1
10km Yakushima 5528315 0 0 0
10km Yakushima 5528333 6 5 3
10km Yakushima 5528305 0 0 0
survey events with inconsistent date or position 0
```
