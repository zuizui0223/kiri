# Kiri：山の霧を指標ごとに取り出す製品インターフェース

## 今回の到達点

地形に対する高さを明示した入力から、**指標別COG、地点JSON、計算用配列、定義を持つmanifest**をまとめて生成する。既存の`ExposureAccumulator`を再利用し、新しい霧推定器や校正モデルは作らない。製品スキーマは1.0.0、状態は`research_prototype`または`synthetic_demo`であり、書き出しの成功は予測精度の検証を意味しない。

山で知りたいのは、どの斜面・標高帯・対象高さが、どの季節や時間に雲に包まれるかである。低い沿岸の山も対象にできるよう、標高1000mなどの一律の山岳マスクは導入しない。広域の対象範囲は既存のglobal_productの設計を維持する。

## データの持ち方と見せ方

| 層 | 内容 | 今回の実装 |
|---|---|---|
| 大気・雲の推定 | 時間×大気カラム×高度／雲層。joint drawsと未知の支持を保持 | 既存`query_liquid`等を利用する上流工程。新規推定なし |
| 対象面での入力 | 地表基準の高さ、対象期間、区間平均値、sourceを明示 | 1時刻区間ずつNPZを読み込む |
| 地図 | 対象期間・高さごとの指標 | 1指標1bandのCOG、全指標のNPZ |
| 地点 | 選択画素の値・座標・高さ・期間 | points.json。欠測はnull |
| 定義と根拠 | 単位、量の種類、native support、モデル、校正の出典 | manifest.jsonと各COGのタグ |

1回の書き出しは、1つの期間と1つの対象高さに対応する。高さや月が違う場合は別の出力先を使う。地図を立体地形に貼ることと、鉛直に霧水を推定することは区別する。地形に沿った2次元の出力を、3次元霧場とは呼ばない。

## 山で意味を固定する項目

対象高度は、入力で使った地形表面の高度に`height_m`を加えたもの。以下を保持する。

| terrain_kind | height_reference | 意味 |
|---|---|---|
| bare_earth_dem | above_bare_earth | 裸地面からの高さ |
| dsm | above_dsm | DSM表面からのオフセット。地上高や林冠高とは自動的に同一視しない |

`vertical_datum`は上流でそろえた基準、または近似の内容を記録する。高度基準の変換自体はこのexporterでは行わない。気象モデルのAGL雲底を使う場合は、元のモデル地形の高度を使って共通基準へ変換する。細かいDEMにそのままAGL雲底を足して雲を地形に追従させない。

裸地面+0.2mと裸地面+30mを別々に出せる。後者はその高度の屋外環境であり、林冠内部、林床湿度、葉の濡れを推定したことにはならない。画素の細かさはnativeな大気情報の細かさと別である。

## 量の種類を混同しない

| quantity_kind | 内容 | 出力での扱い |
|---|---|---|
| liquid_immersion_probability | 定義した屋外高度で液体雲に包まれる確率 | 確率由来の期待時間・時間割合。校正の出典を必須とする |
| visibility_fog_probability | 明示した視程・気象コード等の定義による霧確率 | 同じ積算形式を使い、target_definitionを保持する |
| geometric_contact_score | 雲底・雲頂・地形と仮定に基づく0–1接触指標 | スコア平均・スコア時間積分という名前を維持する |

`calibration_reference`は上流の根拠の宣言であり、文字列を記入してもモデルの校正をこの処理が認定するわけではない。`validation_scope`と`status`は各出力にも残す。

## 実装した12指標

| 確率入力でのID | 単位 | 内容 |
|---|---|---|
| frequency_conditional | 1 | 評価できた時間に限った、確率の時間加重平均 |
| expected_contact_hours_resolved | h | 評価できた区間の確率×区間時間の合計 |
| valid_hours | h | 評価できた時間 |
| scheduled_hours | h | 対象期間全体の時間 |
| missing_hours | h | 評価できなかった時間 |
| coverage | 1 | valid_hours / scheduled_hours |
| weather_only_share_of_resolved | 1 | 評価済み時間のうちweather_onlyの割合 |
| fused_share_of_resolved | 1 | 評価済み時間のうちfusedの割合 |
| lower_expected_contact_hours | h | 不明時間の寄与を0とした時間積分の下限 |
| upper_expected_contact_hours | h | 不明時間の寄与を全時間とした上限 |
| lower_frequency | 1 | 下限を全対象時間で割った値 |
| upper_frequency | 1 | 上限を全対象時間で割った値 |

スコア入力では、上表のfrequencyやexpected hoursという名前を`mean_contact_score_resolved`、`contact_score_integral_resolved_h`等へ変更する。時間積分の単位表示は`score h`とする。これを物理的な霧時間に改名しない。

上下限は、与えられた入力値を固定したうえでの**不明な時間区間による境界**である。校正誤差を含む信頼区間・信用区間ではない。全欠測の対象内画素では時間割合はNaN、coverageは0、境界は0–1になる。対象外の画素は全指標がNaNになる。

## 時間の意味

入力は`input_time_support=interval_mean`を必須とする。区間内を代表するモデル値または区間平均として根拠のある入力を使う。瞬間観測の前後を勝手に延長しない。

- 区間の開始・終了はタイムゾーン付きISO日時とし、UTCへ正規化する。
- 区間は期間内・時間順・非重複を必要とする。
- 対象期間の先頭・途中・末尾の穴は、確率NaN／source=unresolvedとして追加する。
- 出力は対象期間の合計を保ち、取得できた時刻だけの平均を全期間へ外挿しない。
- `snapshot`は拒否する。112時点などの疎な既存sampleを年間時間に変換しない。
- 各区間のsourceは`fused`、`weather_only`、`unresolved`のいずれか。有限値とsourceの支持を一致させる。
- NumPy MaskedArrayは明示拒否する。呼び出し側がmaskをNaNへ変換し、sourceもunresolvedにする。

既存`query_liquid`の`probability_conditional`は、不明なposterior drawを除いた条件付き値である。`resolved_mass < 1`なら、そのまま完全な区間確率として渡してはいけない。NPZの`posterior_resolved_mass`（または`resolved_mass`）を渡すと、有限の値に部分支持がある場合は拒否する。この版ではNaN/unresolvedに戻す。部分支持の上下限を保った時間積分は後続の拡張である。

## 入力と実行

通常の依存関係はrequirements.txt。COG出力にはrequirements-product.txtを使う。

```bash
python -m pip install -r requirements-product.txt
python -m scripts.export_fog_product --manifest input.json --out output/january_height_0p2m --cog --point 20,35
```

`input.json`の構造は以下。`metadata`は上記の量・対象・高さ・期間・根拠を持つ。

```json
{
  "metadata": {
    "quantity_kind": "geometric_contact_score",
    "target_definition": "Defined outdoor cloud-layer contact at the stated height",
    "terrain_kind": "bare_earth_dem",
    "height_reference": "above_bare_earth",
    "height_m": 0.2,
    "vertical_datum": "Name of the common vertical reference",
    "terrain_source": "Exact terrain dataset and version",
    "native_support": "Native atmospheric spatial and temporal support",
    "model_version": "Exact model or commit identifier",
    "validation_scope": "Describe the evidence and supported region",
    "input_time_support": "interval_mean",
    "period_start": "2026-01-01T00:00:00Z",
    "period_end": "2026-01-01T06:00:00Z",
    "status": "research_prototype"
  },
  "grid": {
    "shape": [48, 48],
    "crs": "EPSG:4326",
    "transform": [0.001, 0, 138, 0, -0.001, 37.048]
  },
  "domain_mask_file": "terrain.npz",
  "slots": [
    {"start": "2026-01-01T00:00:00Z", "end": "2026-01-01T01:00:00Z", "file": "slot_0.npz"}
  ]
}
```

各slotのNPZは同じ2次元shapeの`probability`と`source`を持つ。スコア入力でも既存インターフェースの配列キーはprobabilityだが、意味はquantity_kindで固定される。域内外を指定するNPZはbooleanの`domain_mask`を持つ。ファイルパスは入力JSONからの相対パス。画素中心はaffine transformから計算する。初版はEPSG:4326を受け取り、自動的な再投影を行わない。

出力先は新規ディレクトリを指定する。入力の検査と書き出しが完了してから出力を確定し、既存の製品を上書きしない。地点指定は0始まりの`row,col`。

## 山の模式データで実行する

```bash
python -m examples.mountain_product_demo --out data/mountain_product_demo --cog --figure
```

`--figure`にはmatplotlibが必要。仮想の山と3つの雲層区間を使い、0.2mと30mの屋外高度をそれぞれ出力する。期間は6時間、入力があるのは4時間、間の2時間は不明である。雲層は各入力区間内で一定という模式的な条件を明示する。2高さ×12指標のCOG、2つのsummary.npz、定義manifest、地点情報、模式図を生成する。

この例の数値は観測結果でも山岳での予測精度でもない。示すのは、山の表面と雲層の関係を指標別に取り出し、欠測と量の意味を保ったまま配布できることである。

## 次に接続する内容

既存の山岳・地点検証で支持された入力系列を、同じ期間・対象定義・高度基準でこのインターフェースへ渡す。谷・斜面・尾根、標高帯、山を除外した検証結果を出力の根拠に添える。風上・風下はその時刻の風と対応させ、地形だけで機構を確定しない。

持続時間・発生回数には、時間的なつながりの検証を用いる。既存のhourly positive runsは離散的な報告の連続であり、連続した物理的霧時間とは区別する。LWC、LWP、視程、霧水沈着はそれぞれの観測と検証を伴う出力として追加する。今回のmanifestはこれらを`not_computed`に明記し、0を代入しない。

## 参照

- [既存のglobal field contract](GLOBAL_FIELD_AND_ECOLOGY.md)
- [既存のproduct設計](../config/global_product.json)
- [ECMWF: Visibility](https://confluence.ecmwf.int/spaces/FUG/pages/673551698/Section+9.4+Visibility)
- [Taylor et al. 2021: fog-water deposition and visibility](https://acp.copernicus.org/articles/21/14687/2021/)
- [OGC Cloud Optimized GeoTIFF Standard](https://docs.ogc.org/is/21-026/21-026.html)
