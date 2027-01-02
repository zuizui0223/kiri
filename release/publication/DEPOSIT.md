# データの登録に使う記入内容（英語の欄はそのまま貼れる）
対象：RealFog Japan v1.3（1月6日の確かめの後に版を決める）。ZIP 1つ、約38 MB。**登録、DOIの取得、公開のボタンは本人が行う。**

|欄|記入内容|
|---|---|
|Resource type|Dataset|
|Title|RealFog Japan: monthly and three-hourly fog frequency on the mountains of Japan at 500 m resolution, 1991–2020|
|Creators|［本人が記入：氏名、所属、ORCID。共著者も］|
|Publication date|［登録する日］|
|Version|1.3|
|License|Creative Commons Attribution 4.0 International|
|Language|English|
|Keywords|fog; cloud immersion; mountain; Japan; ERA5; species distribution model|
|Related works: Is supplement to|［論文のDOI。採択の後に足す］|
|Related works: Is derived from|https://doi.org/10.1002/qj.3803 （ERA5）|
|Related works: Is documented by|https://github.com/zuizui0223/kiri|
|Funding|［本人が記入］|

## Description
RealFog Japan gives the estimated share of hours with visibility below 1 km (fog, or a site inside cloud) on land above 600 m in Japan, as climatological means for 1991–2020 on a grid of 0.005° (about 500 m; 344,609 cells). Layers cover each month, eight times of day in May–October and November–April, and fog without rain. Each cell has a 68% range.

Hourly fog probability was learned from visibility reports at 63 stations in East Asia, with the ERA5 reanalysis and terrain as predictors. Estimates on 13 mountains (1.5% of the cells) were adjusted with photographs from public cameras, station records or published fog measurements. At 11 foggy mountains never used in fitting, the correlation with observed frequency was 0.93 and the mean absolute error 6.0 percentage points. At nine measured places in Japan not used to set the level, the error was 5.3 points (before local adjustment); on Sado Island the map gives about half of the observed fog.

Use the data to compare mountains, elevations, months and times of day, with elevation in the same model and at least 20 mountains. Do not use it for neighbouring slopes at the same elevation, for single years or days, for amounts of fog water, or for visibility on roads. Most mountains, including the Kyushu Mountains and the Sobo–Katamuki range, have no local check.

The archive holds modelled values only. Source notices are in ATTRIBUTION.md. Reference readings of the photographs were made by an AI model (Claude, Anthropic) and checked against one of the authors on 40 randomly chosen pieces (39 agreed).

## 登録先
|登録先|良い点|注意|
|---|---|---|
|JaLTER|Ecological Research の標準の置き場。大きさの上限（1データ1 GB、1ファイル512 MB）に入る|DOIが付くかは編集部に聞く|
|Zenodo|DOIがすぐ付く。版を重ねられる。1件50 GB、100ファイルまで|Ecological Research の例（Dryad、Figshare、GBIF）に名前がないので、投稿前に編集部に聞く|
