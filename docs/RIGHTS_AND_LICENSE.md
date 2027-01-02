# 元データの条件とライセンス案（2026-12-24、検索で確認。法的助言ではない）
|元データ|確認できた条件|公開への影響|
|---|---|---|
|Sentinel-2（Copernicus）|複製・配布・改変を許可。改変データには "Contains modified Copernicus Sentinel data [年]" の表記が必要|公開可。表記を入れる|
|ESA WorldCover 2021（注意層）|CC BY 4.0|公開可。出典を書く|
|気象庁の霧日数|気象庁HP規約（政府標準利用規約に準拠、CC BY 4.0と互換の旨を地方気象台の規約で確認）。出典と加工の明記が必要|公開可。本庁の規約の本文を公開前に確認|
|台湾中央気象署|公式サイトの資料は出典明記で改変・再利用可。CODiSが同じ条件かは**未確認**|公開前に確認|
|NOAA ISD（日本の局）|米国外の局は、WMO決議40により国際的な商用利用に制限がありうる|集計値を別ファイルに分け、非商用（CC BY-NC）とするか、除く|
## 案
- S2雲頻度＋注意層：CC BY 4.0
- 霧の観測データ集：気象庁・台湾の部分はCC BY 4.0、NOAA由来の表は分けて非商用
- コード：MIT（著者が決める）

# 追記：霧（RealFog）の元データの条件（2027年01月02日 19時41分、公式のページで確認。法的助言ではない）
|元データ|確認したこと|ページ|配布物への影響|
|---|---|---|---|
|ERA5|2025年7月2日から CC BY 4.0|https://forum.ecmwf.int/t/cc-by-licence-to-replace-licence-to-use-copernicus-products-on-02-july-2025/13464|出典を書けば公開できる|
|NOAA ISD|NODDで配る版は「公開で、自由に使える」。古い版の注意（WMO決議40、米国外の局の商用の再配布の制限）は、2021年のWMO統一データ方針で置き換えられた。過去のデータへの適用は、はっきりしない所が残る|https://registry.opendata.aws/noaa-isd 、 https://ecds.ecmwf.int/licences/global-land-observations-data-policy|**局の値は入れていない**。モデルの値だけなので、今のまま続ける|
|台湾中央気象署|ウェブサイトのデータは Open Government Data License（加工・再配布可、出典が必要、CC BY 4.0と互換）。CODiSの名前は、そのページにはない|https://www.cwa.gov.tw/V8/E/information.html 、 https://data.gov.tw/license|局の値は入れていない。CODiSの扱いを署に聞けば、いちばん確か|
|環境省の写真|公共データ利用規約（PDL1.0）。加工したことと、加工した人を書く。摩周湖・旭岳・浄土ヶ浜のカメラは除く（使っていない）|https://www.biodic.go.jp/copyright/terms_of_service.html|写真は入れていない。「加工して作成」と書いてある|
|国土地理院の標高タイル|写真と地形を合わせるのに使っただけ|https://maps.gsi.go.jp/development/ichiran.html|タイルは入れていない|

**読み**：公開を妨げる条件は見つからなかった。はっきりしないのは、NOAAの海外の局の古い注意と、CODiSの2つで、どちらも元の値を配っていない。
