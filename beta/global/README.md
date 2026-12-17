# 1991–2020年 MCI β1 全球入力台帳

[地形判定](https://github.com/zuizui0223/kiri/actions/runs/49936637012)・[WorldCover一覧照合](https://github.com/zuizui0223/kiri/actions/runs/49945988919)・[全球集計と試験タイル照合](https://github.com/zuizui0223/kiri/actions/runs/49945854061)

![入力範囲](coverage.png)

26,475候補のうち山岳画素を含む16,755タイルを [screen.csv](screen.csv) に収録した。地形判定の未取得は0。高度窓を再構成し、287,003列、延べ4,884,684高度点の一致を確認した。集計には全山岳候補を含めた。

|WorldCover 2021|全列で各月に昼夜あり|一部の列のみ完備|完備した列なし|合計|
|---|---:|---:|---:|---:|
|一覧にあり|9,634|206|1,483|11,323|
|一覧外|139|94|5,199|5,432|

各月の30年分の標本をまとめ、各列に昼夜それぞれ最低1時刻あるかを太陽高度から調べた。ERA5実データの取得成否や標本数の十分性は別途検査する。月によって欠ける列が異なるため、完備した列がなくても補間後のタイル全体を無効と決められない。被覆一覧にある場合も、水・氷・最下層代用などのマスク後に有効画素が残る保証はない。欠測はゼロで埋めない。

## 再現

リポジトリ直下から実行。地形ZIPはActions成果物17064661036の原本。地図にはPillowとNoto Sans CJKを使用。

```sh
echo 'a85a34ffd81e35838989795eeca6065b2dbeddd05767691cb21a94972d2d1e61  beta/global/terrain.zip' | sha256sum -c -
unzip -o beta/global/terrain.zip -d global
cp beta/global/cover.json cover.json
PYTHONPATH=. python scripts/mci_beta_plan.py
python scripts/mci_beta_map.py
```

[製品仕様](../README.md) に従い、全月の標本数、既存集計と再描画の一致を確認してから本描画へ進む。公開判定は保留。
