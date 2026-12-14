# MCI 観測資料・測站位置の出典監査

監査日：2026-12-14。基準は Phase C のコミット `05214955f68aa8b85d2161854ad5e7c8d111249f`。
機械可読の記録は [mci_station_metadata_audit.json](../config/mci_station_metadata_audit.json)。

## 今回確定したこと

公式資料の取得と照合を実施した。**山頂観測所の NOAA 座標を、そのまま 90 m の正確な位置として扱うことはできない。**
また、地点の地面高、気圧計の標高、研究施設の標高が同じ意味で記載されているとは限らない。
元の観測報告座標・標高、現在の NOAA 測站履歴、各公式資料の値を分けて保存した。
今回、較正用の座標や標高は変更していない。`release_ready=false` を維持する。

Luquillo の独立した雲中観測は、**公開カタログの内容確認まで完了したが、時系列本体は取得できていない**。
独立検証の実行済み件数は 0 である。取得できなかったことを「霧なし」の観測として数えない。

## 観測所の照合

下表の距離は Phase C の報告座標と公式資料の数値座標との測地距離である。
歴史資料で測地系が明記されていない場合も WGS84 とみなして計算したスクリーニング値であり、精密測量ではない。
現在の施設位置を、そのまま 1991–2020 年全体へ適用する根拠にはしない。

| 観測所・NOAA ID | Phase C の報告座標・標高 | 照合した公式資料 | 報告座標からの距離 | 判断 |
|---|---|---|---:|---|
| 玉山 `46755099999` | 23.483 N, 120.950 E, 3850 m | CWA 現在表：23.487180 N, 120.959430 E, 3844.8 m | 1069 m | 2007 年の公式座標とも食い違う。適用期間を解決するまで置換しない |
| Säntis `06680099999` | 47.250 N, 9.350 E, 2500 m | MeteoSwiss：47.249447 N, 9.343469 E、地点高 2501 m、気圧計高 2494 m | 498 m | WIGOS ID は一致。歴史的な観測位置・高さを区別する |
| Jungfraujoch `06730099999` | 46.550 N, 7.9833333 E, 3576 m | MeteoSwiss：46.547556 N, 7.985444 E、地点高 3571 m、気圧計高 3576 m | 316 m | NOAA の標高値は現在の気圧計高と一致する。別地点の Ostgrat と混同しない |
| Izaña `60010099999` | 28.3166666 N, 16.500 W, 2368 m | AEMET 研究施設：28.3089833 N, 16.4993833 W, 2372.899 m | 854 m | 施設の座標と歴史的な SYNOP 観測点との対応が未確認 |
| Lhasa `55591099999` | 29.6666667 N, 91.1333333 E, 3650 m | CMA 高層観測所一覧：29.67 N, 91.13 E, 3648.9 m | 491 m | 公的資料は市内 Lhasa の識別を支持。現在履歴の Gonggar 空港へ移さない |
| 日月潭／Joyutang `46765099999` | 23.883 N, 120.850 E, 1015 m | CWA 現在表：23.881325 N, 120.908050 E, 1017.5 m | 5915 m | NOAA 値が古い経度を保持している可能性が高い。移転・再建履歴を扱う必要がある |

### 台湾：古い座標と現在の座標の違いは単純な標高誤差ではない

[CWA の現在の測站一覧](https://hdps.cwa.gov.tw/static/state.html)を実際に取得した。
同表の「資料起始日期」は観測系列の開始日であり、記載座標がその日から不変であったことを意味しない。

さらに、中央気象局が 2009 年 12 月に刊行した
[Statistics of Climate Changes in Taiwan 1897–2008](https://photino.cwa.gov.tw/rdcweb/lib/clm/rep/2008_rep.pdf)
の付録を取得し、PDF の表を目視確認した。
玉山の 1991–1995 年欄は地点高 3844.8 m・気圧計高 3845.7 m とするが、2007 年欄の座標は
23°29′21.49″ N, 120°57′06.26″ E で、現在表とは一致しない（PDF 27 ページ、冊子 47–48 ページ）。

日月潭には、1983 年の新庁舎移転、1999 年地震後の車庫への一時移動と再建、2005 年の再測量が記載されている。
1983 年欄の経度は 120°54′、それ以前の値は 120°51′である。Phase C の 120.85° は後者に一致する
（PDF 28 ページ、冊子 50 ページ）。この履歴を現在の一点へ圧縮しない。

### スイス：測站高と気圧計高を分ける

[MeteoSwiss の公式 CSV](https://data.geo.admin.ch/ch.meteoschweiz.ogd-smn/ogd-smn_meta_stations.csv)を取得し、
`JUN`／`SAE` の WIGOS ID、WGS84 座標、地点高、気圧計高を保存した。出典表示：**Source: MeteoSwiss**。
ファイルの説明は[公式 Open Data Documentation](https://opendatadocs.meteoswiss.ch/a-data-groundbased/a1-automatic-weather-stations)にある。

1987 年 2 月刊行の[スイス気象局 Working Report 140](https://www.meteosuisse.admin.ch/dam/jcr:a309f06f-9df1-4918-a469-4d6ac60706f2/arbeitsbericht140.pdf)
表 1 には、Jungfraujoch の旧スイス国土座標 641930 / 155275 と標高 3580 m、
Säntis の 744100 / 234900 と標高 2490 m が記載されている。
国土座標を EPSG:21781 として換算すると現在の地点付近に位置するが、連続した観測機器の履歴までは確認できない。

[HFSJG の観測所自身の説明](https://www.hfsjg.ch/meteo/index.html)では、Jungfrau Ostgrat は
46.54543 N, 7.97152 E, 3706 m にあり、同地点での稼働開始は 2020-09-10 である。
これは歴史的な Jungfraujoch `06730` の代替位置として使わない。

### Izaña と Lhasa

[AEMET の施設位置ページ](https://izana.aemet.es/site-location/)は Izaña の精密な施設座標を示す。
ただし、そこには NOAA `60010` の各年の観測機器位置・高度を示す対応表がないため、自動的な置換は保留した。

[CMA の高層観測所一覧](https://k.data.cma.cn/pic/static/doc/B/B.0011.0001C/UPAR_CHN_MUL_STATION.pdf)は
`55591` を Lhasa 市内の座標に置く。
2010 年の観測キャンペーンを報告した[原著論文](https://doi.org/10.1029/2012GL052996)も、同じ WMO ID と市内の位置・3650 m の標高を記載する。
これらは、Phase C の報告座標を約 46 km 離れた現在履歴の空港位置へ上書きしない判断を支持する。
高層観測の資料が地上視程計の 90 m 以内の位置を保証するわけではない。

## 地形との照合で分かったこと

既存 GLO-90 キャッシュの同じ地点抽出方法で、公式の現在座標を使った場合の DSM 値も計算した。
例えば玉山の地点高と DSM の差は、Phase C の +799 m に対して現在座標では +27 m、Säntis は +296 m に対して +79 m、
Jungfraujoch は +241 m に対して +82 m となった。
これは**元の座標精度が地形補正項に強く影響し得るという診断**である。
現在座標の歴史的正しさや、雲中予測精度の改善を検証した結果ではない。
DSM と最もよく合う候補を選ぶ処理は行っていない。計算値、原座標、候補座標、DSM キャッシュの SHA256 は監査 JSON に残した。

## Luquillo 独立雲中観測の取得状況

[USGS の公式カタログ](https://www.usgs.gov/data/temperature-relative-humidity-and-cloud-immersion-data-luquillo-mountains-eastern-puerto-rico)は、
DOI `10.5066/P9UQCN4T` に、675 m と 1006 m の森林サイトで 2014 年 4 月から 2018 年 11 月に得られた
30 分間隔のカメラ由来の雲中／晴天二値系列が含まれると記載する。
この対象は独立検証用に保持する。

今回の取得結果は次のとおり。HTTP の記録、取得時刻、応答サイズ、SHA256 は監査 JSON の `retrieval_ledger` に保存した。

| 公開経路 | 実際の結果 | 得られたもの |
|---|---|---|
| ScienceBase の公開アイテム JSON | HTTP 403、25 bytes | `Your request was blocked.` という応答のみ |
| USGS の公式 FGDC/XML メタデータ URL | HTTP 403、25 bytes | 同じ遮断応答のみ |
| data.gov のカタログと公開 harvest record | HTTP 200 | DOI と XML へのリンクを含むメタデータ。時系列や直接 CSV URL はない |
| HydroShare の旧研究関連リソース | HTTP 200 | DOI `10.5066/F7HQ3X52` の説明と外部リンク。実データの複製ではない |

[HydroShare の当該ページ](https://www.hydroshare.org/resource/d346b889cf764d508940f6f14943e39c/)は
内容が外部リンクであり、リンク先のデータを保管していないことを明記する。
検索結果に「データ」が現れたことだけで、観測を取得できたとは判定しない。
実ファイル名、時刻帯、欠測値、二値ラベルの符号、正確な座標、行数は未確認である。

代替候補の[Luquillo の時間別 ceilometer データ](https://acp.copernicus.org/articles/17/7245/2017/acp-17-7245-2017-assets.html)は
公開原著論文のデータリンクでは DOI `10.2737/RDS-2017-0023` である。以前の候補にあった `10.4273/...` を確定した DOI として扱わない。
[別の USDA データセット `10.2737/RDS-2022-0050`](https://agdatacommons.nal.usda.gov/articles/dataset/Luquillo_Experimental_Forest_atmospheric_and_high_and_mid_elevation_weather_data/27010285)
は日平均の ceilometer・気象系列である。
どちらも、森林中の同一点・同時刻の直接雲中ラベルに置き換えない。

### GitHub Actions で再現する取得プローブ

`scripts/mci_external_probe.py` は、[ScienceBase の公式 API 説明](https://www.usgs.gov/sciencebase-instructions-and-documentation/item-core-model)
に従う同一アイテムの `?format=json` と、上記 USGS XML を通常の匿名 HTTPS で読む。
JSON のアイテム ID が一致した場合だけ、返された `files` と `webLinks` の実際の公開ダウンロード URL を候補にする。
ファイル名や子アイテムを推測せず、ログインや別の認証情報は使わない。

```sh
python -m scripts.mci_external_probe --download-files --out results/external
```

出力先は新しい空のディレクトリとする。`summary.json` に HTTP 状態、応答サイズ、SHA256、リダイレクト、
取得できたファイルと各判定を保存する。既定の保持上限はメタデータ応答ごとに 5 MB、添付ごとに 20 MB、添付全体で 50 MB。
CSV の構造的なレコード数や ZIP の内容一覧は確認するが、時刻帯や二値ラベルの意味を推測して検証データへ変換しない。
取得不能も記録可能な結果として終了コード 0 を返すため、ジョブが成功しても `source_unavailable` は取得未了を意味する。
実ファイルが取得できた場合も状態は `files_acquired_semantics_unverified` とし、別途内容を確認するまでは
`validated_observation_rows=0`、`external_validation_executed=false`、`release_ready=false` を保つ。
このプローブのデータは較正やハイパーパラメータ選択に入力しない。

## 較正での扱い

- 今回の資料は観測所の整合性監査であり、モデルへの新しい「正解」や座標補正ファイルではない。
- 元の報告座標・高度を保存し、将来の修正は出典・適用期間・観測機器の対応を持つ別バージョンとして行う。
- 時間的適用が不明な現在座標を用いる場合は、事前に定めた感度解析と明示する。結果を見て候補座標を選ばない。
- 報告がない時間、天気ラベルが判別できない時間、取得できない独立資料をゼロにしない。
- 本監査だけで全球平年値、90 m の実効精度、霧水供給量、雲底上昇、持続時間の検証済みを主張しない。
