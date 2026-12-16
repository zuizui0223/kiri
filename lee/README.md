# Kiri 山岳版　雲水の消失と再形成

屋久島と佐渡北部で2020年2月・7月の各1〜7日 UTC を試算した。風上5 kmの少雲・未飽和の空気が地形に沿って移動する場合に、どこまで液水が残るか、いったん消失した後で再び形成されるかを調べる。

[翌年の7月にも差が続くかを調べた結果と風向別の図](../docs/LEE_CROSS_YEAR.md)も参照。ここで配布する地図と立体ビューの対象は2020年。

![3つの経路の例](../docs/assets/Kiri_Lee_Profiles.png)

## 地図を使う

- [64枚の単一バンド地図と変数一覧](layers/index.csv)と[単位・分母の説明](layers/README.md)。地図フォルダは[屋久島](layers/N30E130/)と[佐渡北部](layers/N38E138/)。EPSG:4326、3秒角、欠測−9999。
- [地図と立体ビューのビルド](https://github.com/zuizui0223/kiri/actions/workflows/lee-export.yml)の成功した実行から Kiri-Lee-2020 をダウンロードする。展開して Kiri_Lee.html をブラウザで開く。配布用 ZIP に地図と標高レイヤー、凡例、検査表、図も収録。外部通信は不要。
- [方法と数値検証](../docs/MOUNTAIN_LEE.md)、[山域別集計](regions.csv)、[地形条件別の比較](terrain_summary.csv)、[出発条件への感度](summary.csv)。再形成割合は終点の飽和高度条件を満たし、かつ液水混合比が乾燥空気1 kgあたり0.01 g以上となった時点を分母とする。

![2地域の比較](../docs/assets/Kiri_Lee_Comparison.png)

## 手元で再出力する

リポジトリのルートで Python 3.11、NumPy、rasterio、Matplotlib、日本語フォント Noto Sans CJK を使用する。地図の再梱包に元の気象ファイルは必要ない。

    python -m scripts.lee_export
    cd dist
    sha256sum -c Kiri_Lee_Release.zip.sha256

この処理は格納済みのCOGを読み直し、地図、HTML、図、品質検査結果を再構成する。気象からの物理計算は別処理である。立体の高さは地形に対応する。大気はERA5の0.25度格子を補間した。現地での霧の発生率や年間の気候値は推定していない。氷相を扱わないため2月の佐渡北部では特に注意が必要。

![雲水の残存・再形成](../docs/assets/Kiri_Lee_Map.png)
