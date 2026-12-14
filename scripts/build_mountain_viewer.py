"""Build an offline terrain viewer from sampled-cloud product bundles.

Display vertices retain exact source pixel values. A mesh cell is drawn only
when every intervening native DSM pixel is finite; this prevents decimation
from connecting across ocean or missing terrain. The viewer does not estimate
any additional atmosphere, terrain, or fog quantity.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np

from kiri.product_export import validate_grid


ANNUAL = "annual_model_cloud_fraction"
HEIGHT = "dsm_height_m"
CLASS = "mountain_class"
MONTHLY = tuple(f"monthly_model_cloud_fraction_{month:02d}" for month in range(1, 13))
METRICS = (
    ANNUAL, *MONTHLY, "day_model_cloud_fraction", "night_model_cloud_fraction",
    "night_minus_day_model_cloud_fraction", "monthly_range_model_cloud_fraction",
    "dry_weighted_model_cloud_fraction", "lowest_level_substitution_share", HEIGHT, CLASS,
)


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _native_cells_all(mask, rows, cols):
    """Check inclusive native rectangles between adjacent display vertices."""
    integral = np.pad(np.cumsum(np.cumsum(mask.astype(np.int64), 0), 1), ((1, 0), (1, 0)))
    r0, r1 = rows[:-1], rows[1:] + 1
    c0, c1 = cols[:-1], cols[1:] + 1
    count = (integral[np.ix_(r1, c1)] - integral[np.ix_(r0, c1)]
             - integral[np.ix_(r1, c0)] + integral[np.ix_(r0, c0)])
    return count == (r1-r0)[:, None] * (c1-c0)[None, :]


def _finite_list(values):
    values = np.asarray(values)
    return np.where(np.isfinite(values), values, None).tolist()


def _product(path, label, max_dimension):
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    metadata = manifest.get("metadata", {})
    if (metadata.get("quantity_kind") != "model_cloud_fraction_diagnostic"
            or metadata.get("terrain_kind") != "dsm"
            or metadata.get("height_reference") != "above_dsm"
            or metadata.get("height_m") != 0):
        raise ValueError("viewer requires model cloud diagnostics evaluated at DSM + 0 m")
    period = metadata.get("source_period")
    if (not isinstance(period, dict) or not all(isinstance(period.get(k), int)
            and not isinstance(period.get(k), bool) for k in ("start_year", "end_year"))
            or not 1 <= period["start_year"] <= period["end_year"] <= 9998):
        raise ValueError("source period must contain ordered integer years")
    grid = validate_grid(manifest["grid"])
    a, b, c, d, e, f = grid["transform"]
    if b != 0 or d != 0 or a <= 0 or e >= 0:
        raise ValueError("viewer requires a north-up geographic grid")
    catalog = manifest.get("indicators")
    if not isinstance(catalog, list) or any(not isinstance(x, dict) for x in catalog):
        raise ValueError("product needs an indicator catalog")
    definitions = {x.get("id"): x for x in catalog}
    if len(definitions) != len(catalog) or set(definitions) != set(METRICS):
        raise ValueError("viewer requires exactly the 21 sampled-cloud product indicators")
    with np.load(path / "summary.npz", allow_pickle=False) as source:
        if set(source.files) != set(METRICS):
            raise ValueError("manifest and NPZ indicator names must match")
        layers = {key: np.asarray(source[key], dtype=float) for key in METRICS}
    if any(v.shape != tuple(grid["shape"]) or np.isinf(v).any() for v in layers.values()):
        raise ValueError("layers must have the declared shape without infinite values")
    if definitions[HEIGHT].get("unit") != "m" or any(
            definitions[key].get("unit") != "1" for key in METRICS if key != HEIGHT):
        raise ValueError("unexpected diagnostic units")
    domain = np.isfinite(layers[HEIGHT])
    if not domain.any():
        raise ValueError("no finite DSM pixels")
    mountain = domain & np.isfinite(layers[CLASS]) & (layers[CLASS] > 0)
    classes = layers[CLASS][domain]
    if not np.isfinite(classes).all() or np.any((classes < 0) | (classes > 6) | (classes != np.floor(classes))):
        raise ValueError("mountain classes must be finite integer codes 0..6 within the DSM")
    rr, cc = np.where(domain)
    crop = [int(rr.min()), int(rr.max()+1), int(cc.min()), int(cc.max()+1)]
    stride = max(1, int(math.ceil(max(crop[1]-crop[0], crop[3]-crop[2]) / max_dimension)))
    rows = np.arange(crop[0], crop[1], stride, dtype=int)
    cols = np.arange(crop[2], crop[3], stride, dtype=int)
    if len(rows) < 2 or len(cols) < 2:
        raise ValueError("display requires at least two sampled rows and columns")
    sample_domain = domain[np.ix_(rows, cols)]
    flat = np.flatnonzero(sample_domain)
    if not len(flat):
        raise ValueError("decimation omitted all finite terrain; increase max_dimension")
    row_ids = rows[flat // len(cols)]
    col_ids = cols[flat % len(cols)]
    lon = c + a * (col_ids + .5)
    lat = f + e * (row_ids + .5)
    lon0, lat0 = float((lon.min()+lon.max())/2), float((lat.min()+lat.max())/2)
    if np.any(np.abs(lat) > 90) or abs(lat0) >= 89:
        raise ValueError("local metric viewer is limited to non-polar geographic tiles")
    x = 6371 * np.cos(np.deg2rad(lat0)) * np.deg2rad(lon-lon0)
    y = 6371 * np.deg2rad(lat-lat0)
    index = np.full(sample_domain.size, -1, dtype=int)
    index[flat] = np.arange(len(flat))
    index = index.reshape(sample_domain.shape)
    cells_ok = _native_cells_all(domain, rows, cols)
    mountain_cells = _native_cells_all(mountain, rows, cols)
    cy, cx = np.nonzero(cells_ok)
    # a,c,b and b,c,d orient faces upwards because native rows run north to south.
    cells = np.column_stack((index[cy, cx], index[cy, cx+1],
                             index[cy+1, cx], index[cy+1, cx+1],
                             mountain_cells[cy, cx].astype(int))).tolist()
    values, invalid_cells, full_ranges = {}, {}, {}
    for key, layer in layers.items():
        values[key] = _finite_list(layer[row_ids, col_ids])
        valid = domain & np.isfinite(layer)
        support = _native_cells_all(valid, rows, cols)
        invalid_cells[key] = np.flatnonzero(~support[cy, cx]).tolist()
        finite = layer[valid]
        full_ranges[key] = ([float(finite.min()), float(finite.max())] if len(finite) else [None, None])
    visible_mountain = layers[CLASS][row_ids, col_ids] > 0
    possible = np.flatnonzero(visible_mountain & np.isfinite(layers[ANNUAL][row_ids, col_ids]))
    if not len(possible):
        possible = np.arange(len(flat))
    centre = [float(x[possible].mean()), float(y[possible].mean())]
    selected = int(possible[np.argmin((x[possible]-centre[0])**2 + (y[possible]-centre[1])**2)])
    source_provenance = metadata.get("provenance", {})
    result = {
        "label": label, "tile_id": str(source_provenance.get("tile_id", path.name)),
        "metadata": metadata, "definitions": definitions,
        "source_manifest_sha256": _sha256(path / "manifest.json"),
        "source_npz_sha256": _sha256(path / "summary.npz"),
        "source_grid": grid, "source_finite_dsm_pixels": int(domain.sum()),
        "source_mountain_pixels": int(mountain.sum()),
        "display": {"crop_row_col_exclusive": crop, "stride_pixels": stride,
                    "sample_grid_shape": [len(rows), len(cols)], "vertex_count": len(flat),
                    "mesh_cell_count": len(cells), "origin_lon": lon0, "origin_lat": lat0,
                    "source_spacing_arcsec": [a*3600, -e*3600],
                    "sample_spacing_arcsec": [a*3600*stride, -e*3600*stride],
                    "method": "Exact source pixel centres and values; regular decimation without averaging.",
                    "mesh_support": "Only rectangles whose intervening native DSM pixels are all finite are meshed. Colours also require all intervening native indicator pixels to be finite. Thin terrain may be omitted.",
                    "horizontal_coordinates": "Local equirectangular km; sphere radius 6371 km and cosine of the stated origin latitude."},
        "row": row_ids.tolist(), "col": col_ids.tolist(),
        "lon": lon.tolist(), "lat": lat.tolist(), "x_km": x.tolist(), "y_km": y.tolist(),
        "height_m": values[HEIGHT], "mountain_class": [int(v) for v in layers[CLASS][row_ids, col_ids]],
        "values": values, "cells": cells, "invalid_cells": invalid_cells,
        "full_source_ranges": full_ranges, "initial_vertex": selected,
    }
    json.dumps(result, ensure_ascii=False, allow_nan=False)
    return result


def prepare_payload(product_dirs, labels, max_dimension=160):
    """Read products and return finite, JSON-safe display data and provenance."""
    if (not isinstance(max_dimension, int) or isinstance(max_dimension, bool)
            or not 2 <= max_dimension <= 300):
        raise ValueError("max_dimension must be an integer from 2 to 300")
    if len(product_dirs) != len(labels) or not product_dirs:
        raise ValueError("provide a label for each product")
    if any(not isinstance(label, str) or not label.strip() for label in labels):
        raise ValueError("labels must be nonempty strings")
    products = [_product(path, label, max_dimension) for path, label in zip(product_dirs, labels)]
    periods = {json.dumps(p["metadata"]["source_period"], sort_keys=True) for p in products}
    if len(periods) != 1:
        raise ValueError("one viewer must use a common source period")
    cloud = [key for key in METRICS if key not in (
        "night_minus_day_model_cloud_fraction", "lowest_level_substitution_share", HEIGHT, CLASS)]
    cloud_max = max([p["full_source_ranges"][k][1] for p in products for k in cloud
                     if p["full_source_ranges"][k][1] is not None] or [.05])
    difference_max = max([abs(v) for p in products
                          for v in p["full_source_ranges"]["night_minus_day_model_cloud_fraction"]
                          if v is not None] or [.005])
    height_max = max(p["full_source_ranges"][HEIGHT][1] for p in products)
    height_min = min(p["full_source_ranges"][HEIGHT][0] for p in products)
    return {
        "schema_version": "kiri.mountain_viewer.v1",
        "source_period": products[0]["metadata"]["source_period"], "products": products,
        "metric_order": list(METRICS),
        "colour_limits": {"cloud": [0, max(.05, math.ceil(cloud_max/.05)*.05)],
                          "difference": [-max(.005, math.ceil(difference_max/.005)*.005),
                                         max(.005, math.ceil(difference_max/.005)*.005)],
                          "substitution": [0, 1],
                          "height": [min(0, height_min), max(1, height_max)],
                          "class": [0, 6]},
        "interpretation": "DSM terrain with sampled model diagnostics draped on it, not a cloud volume. No interpolation across native missing terrain or missing indicator cells. Display vertices are decimated source pixels, not new atmospheric observations.",
    }


def _json_for_html(payload):
    """Keep data text from terminating its script element."""
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    for old, new in (("<", "\\u003c"), (">", "\\u003e"), ("&", "\\u0026"),
                     ("\u2028", "\\u2028"), ("\u2029", "\\u2029")):
        text = text.replace(old, new)
    return text


def build_viewer(product_dirs, labels, output, max_dimension=160):
    """Write one standalone HTML atomically, preserving an existing output."""
    output = Path(output)
    if os.path.lexists(output):
        raise FileExistsError("output already exists: " + str(output))
    payload = prepare_payload(product_dirs, labels, max_dimension)
    try:
        import plotly
        from plotly.offline.offline import get_plotlyjs
    except ImportError as exc:
        raise ImportError("viewer export requires Plotly; install requirements-viewer.txt") from exc
    payload["renderer"] = {"name": "Plotly", "python_version": plotly.__version__,
                           "assets": "Embedded JavaScript; no remote assets or requests required."}
    document = (_HTML.replace("__PLOTLY_JS__", get_plotlyjs().replace("</script", "<\\/script"), 1)
                .replace("__KIRI_DATA__", _json_for_html(payload), 1))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".html", prefix=".kiri-viewer-",
                                     encoding="utf-8", dir=output.parent, delete=False) as temporary:
        staged = Path(temporary.name)
        try:
            temporary.write(document)
        except BaseException:
            staged.unlink(missing_ok=True)
            raise
    try:
        os.link(staged, output)
    finally:
        staged.unlink(missing_ok=True)
    return {"output": str(output.resolve()), "size_bytes": output.stat().st_size,
            "sha256": _sha256(output), "source_period": payload["source_period"],
            "renderer": payload["renderer"],
            "products": [{"tile_id": p["tile_id"], "display": p["display"],
                          "source_manifest_sha256": p["source_manifest_sha256"],
                          "source_npz_sha256": p["source_npz_sha256"]} for p in payload["products"]]}


_HTML = r'''<!doctype html>
<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Kiri — 山の雲量をみる</title>
<style>
:root{color-scheme:light;--ink:#163630;--muted:#536c66;--line:#d6e2dd;--paper:#f3f7f4;--accent:#176e64}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.6 system-ui,-apple-system,"Noto Sans CJK JP","Hiragino Kaku Gothic ProN","Yu Gothic","Segoe UI",sans-serif}
main{max-width:1450px;margin:auto;padding:26px 28px 44px}h1,h2,p{margin:0}header{display:flex;gap:18px;justify-content:space-between;align-items:flex-start;margin-bottom:22px}
h1{font-size:29px;letter-spacing:.01em;line-height:1.3}h2{font-size:17px}header p{margin-top:9px;color:var(--muted);max-width:950px}.badge{white-space:nowrap;background:#e3eee7;border:1px solid #bfd4c8;border-radius:20px;padding:5px 13px;font-size:12px}
.controls{display:grid;grid-template-columns:1.1fr 1.4fr auto 1fr;gap:17px;align-items:end;padding:18px;background:#fff;border:1px solid var(--line);border-radius:14px}
label{font-size:12px;font-weight:650;display:block}select{display:block;width:100%;margin-top:5px;padding:10px 12px;border:1px solid #b9cec4;border-radius:8px;background:#fff;color:var(--ink);font:inherit;min-height:44px}
.checkbox{display:flex;align-items:center;gap:7px;min-height:44px;font-size:14px;white-space:nowrap}input[type=checkbox]{accent-color:var(--accent);width:18px;height:18px}
input[type=range]{width:100%;accent-color:var(--accent);margin:12px 0 6px}.range-label{display:flex;justify-content:space-between;gap:8px}
.summary{display:flex;gap:8px 22px;flex-wrap:wrap;margin:14px 2px;color:var(--muted);font-size:12px}.summary strong{color:var(--ink);font-weight:650}
.plots{display:grid;grid-template-columns:1fr 1.2fr;gap:18px}.panel{background:#fff;border:1px solid var(--line);border-radius:14px;overflow:hidden}.panelhead{padding:15px 19px 2px}.panelhead p{font-size:12px;color:var(--muted);margin-top:3px}.chart{height:450px;min-width:0}.status{min-height:24px;font-size:12px;color:var(--muted);margin:8px 2px}
.details-grid{display:grid;grid-template-columns:1fr 1.2fr;gap:18px;margin-top:8px}.point{padding:20px}.point h2{margin-bottom:10px}.point-name{font-size:13px;color:var(--muted);margin-bottom:12px}
.point-values{display:grid;grid-template-columns:1fr 1fr;gap:12px}.readout{background:#f4f8f5;padding:10px 12px;border-radius:8px}.readout .label{font-size:11px;color:var(--muted)}.readout .value{font-size:21px;font-weight:650;line-height:1.5;overflow-wrap:anywhere}.readout.full{grid-column:1/-1}.readout.full .value{font-size:25px}
.small{font-size:12px;color:var(--muted)}button{background:var(--accent);color:#fff;border:0;border-radius:8px;padding:10px 15px;cursor:pointer;font:inherit;font-size:13px;margin-top:14px;min-height:42px}button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #53a694;outline-offset:3px}
#season-chart{height:300px}.definitions{margin-top:18px;padding:17px 20px;background:#fff;border:1px solid var(--line);border-radius:14px}.definitions p{font-size:13px;margin-top:8px}.definitions summary{cursor:pointer;font-size:13px;font-weight:650}.definitions pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:11px;background:#f4f8f5;padding:12px}
.meaning{margin:2px 0 15px;font-size:13px;color:var(--muted)}.error{color:#a23823}
@media(max-width:900px){main{padding:20px 15px 32px}.controls{grid-template-columns:1fr 1fr}.plots,.details-grid{grid-template-columns:1fr}.chart{height:410px}header{gap:8px}h1{font-size:25px}}
@media(max-width:480px){main{padding:16px 10px 24px}.controls{gap:12px;padding:13px;grid-template-columns:1fr}.controls .checkbox{min-height:30px}.range-label{font-size:12px}.badge{font-size:10px;padding:4px 9px}.chart{height:355px}.point{padding:15px}.panelhead{padding:13px 14px 0}.summary{gap:5px 12px}.point-values{gap:8px}.readout{padding:9px 10px}.readout .value{font-size:18px}#season-chart{height:280px}header p{font-size:13px}}
</style></head><body><main>
<header><div><h1>Kiri <span style="font-weight:400">| 山の雲量をみる</span></h1>
<p>山の表面にモデル雲量を重ねています。平面図で地点を選び、立体地形を回転しながら、季節や昼夜の違いを確かめられます。</p></div><span class="badge">研究試作</span></header>
<section class="controls" aria-label="表示条件">
<label>地域<select id="tile-select"></select></label>
<label>色で表示する指標<select id="metric-select"></select></label>
<label class="checkbox"><input id="mountains-only" type="checkbox" checked>山岳域を色で表示</label>
<label><span class="range-label"><span>立体地形の垂直誇張</span><output id="vertical-value">2.0 倍</output></span><input id="vertical-scale" type="range" min="1" max="10" value="2" step="0.5"></label>
</section>
<div class="summary"><span>対象期間 <strong id="period"></strong></span><span>評価面 <strong>DSM 表面 + 0 m</strong></span><span>元の大気格子 <strong>0.25°</strong></span><span id="display-info"></span></div>
<p class="meaning" id="metric-meaning"></p>
<div class="plots">
<section class="panel"><div class="panelhead"><h2>平面図</h2><p>点を押すと、元の画素中心の値が下に表示されます。</p></div><div id="map-chart" class="chart" aria-label="山岳モデル雲量の平面図"></div></section>
<section class="panel"><div class="panelhead"><h2>立体地形</h2><p>ドラッグで回転。高さは DSM、色は選択した指標です。</p></div><div id="terrain-chart" class="chart" aria-label="DSM立体地形"></div></section>
</div><p class="status" id="status" role="status" aria-live="polite">描画を準備しています。</p>
<div class="details-grid">
<section class="panel point"><h2>選択した地点</h2><p class="point-name" id="point-location"></p>
<div class="point-values"><div class="readout full"><div class="label" id="point-metric-label"></div><div class="value" id="point-metric-value"></div></div>
<div class="readout"><div class="label">DSM の高度</div><div class="value" id="point-height"></div></div><div class="readout"><div class="label">山岳区分</div><div class="value" id="point-class"></div></div></div>
<p class="small" id="point-pixel" style="margin-top:10px"></p><button id="download-point" type="button">この地点の値を保存</button></section>
<section class="panel"><div class="panelhead"><h2>この地点の月別モデル雲量</h2><p>12 か月の標本平均。線は月の順序を示します。</p></div><div id="season-chart" aria-label="選択した地点の月別モデル雲量"></div></section>
</div>
<details class="definitions"><summary>データの条件と出典</summary>
<p>雲量は 0–1 のモデル診断値です。地上で観測された霧の確率、水量、濃さ、持続時間を表していません。立体表示は植生や構造物を含む DSM の地形で、霧の厚み・体積ではありません。</p>
<p>各年各月 4 日、各日 8 UTC 時刻の疎な標本です。年間値は月別平均を非うるう年の月日数で加重します。昼・夜は月内で別々に平均してから月加重します。</p>
<p>色の尺度は地域・月の切替で共通です。夜−昼の差は 0 を中心に負値も表示します。灰色は色の対象外の地形または指標が欠測の地形です。</p>
<p id="sampling-note"></p><p>平面・立体の東西／南北座標は、表示域の中心を原点とする局所距離（km、球面近似）です。立体の高度軸は km で、垂直誇張は表示された倍率です。</p>
<p>海や欠測を越える面は作りません。元の地形が連続していても、表示の間引きにより細い地形・小さい島・最高点が省略されることがあります。精密な値の取得には元のラスターを用いてください。</p>
<pre id="provenance"></pre></details>
</main><script id="kiri-data" type="application/json">__KIRI_DATA__</script>
<script>__PLOTLY_JS__</script>
<script>
(function(){
"use strict";
const DATA=JSON.parse(document.getElementById("kiri-data").textContent);
const el=id=>document.getElementById(id);
const fontFamily=getComputedStyle(document.body).fontFamily;
const tileSelect=el("tile-select"), metricSelect=el("metric-select");
const config={responsive:true,displaylogo:false,scrollZoom:false,modeBarButtonsToRemove:["select2d","lasso2d"]};
let selected=0,rendering=false,requested=false,renderVersion=0,lastCameraView="";
const mobileLayout=window.matchMedia("(max-width:500px)");
const MONTHS=Array.from({length:12},(_,i)=>"monthly_model_cloud_fraction_"+String(i+1).padStart(2,"0"));
const titles={
annual_model_cloud_fraction:"年間平均のモデル雲量",day_model_cloud_fraction:"昼の平均モデル雲量",
night_model_cloud_fraction:"夜の平均モデル雲量",night_minus_day_model_cloud_fraction:"夜 − 昼のモデル雲量",
monthly_range_model_cloud_fraction:"月別の最大 − 最小",dry_weighted_model_cloud_fraction:"少降水時の雲量の寄与",
lowest_level_substitution_share:"最下層の値を代用した割合",dsm_height_m:"DSM の高度",mountain_class:"山岳区分（Kapos）"};
MONTHS.forEach((key,i)=>titles[key]=(i+1)+"月の平均モデル雲量");
function product(){return DATA.products[Number(tileSelect.value)];}
function finite(value){return typeof value==="number"&&Number.isFinite(value);}
function show(value,digits=6){return finite(value)?value.toFixed(digits):"欠測";}
function colour(key){
  let group="cloud",scale="Viridis",title="雲量";
  if(key==="night_minus_day_model_cloud_fraction"){group="difference";scale=[[0,"#2166ac"],[.5,"#f7f7f7"],[1,"#b35806"]];title="夜 − 昼";}
  else if(key==="lowest_level_substitution_share"){group="substitution";scale="Cividis";title="代用率";}
  else if(key==="dsm_height_m"){group="height";scale="Earth";title="高度 (m)";}
  else if(key==="mountain_class"){group="class";scale=[[0,"#d2d9d4"],[.0833,"#d2d9d4"],[.0834,"#762a83"],[.2499,"#762a83"],[.25,"#9970ab"],[.4166,"#9970ab"],[.4167,"#c2a5cf"],[.5833,"#c2a5cf"],[.5834,"#5aae61"],[.7499,"#5aae61"],[.75,"#1b7837"],[.9166,"#1b7837"],[.9167,"#00441b"],[1,"#00441b"]];title="区分";}
  else if(key==="monthly_range_model_cloud_fraction")title="月別差";
  const limits=DATA.colour_limits[group];
  return {min:limits[0],max:limits[1],scale:scale,title:title,group:group};
}
function meaning(key){
  if(key==="night_minus_day_model_cloud_fraction")return "夜の年間集計 − 昼の年間集計。正は夜、負は昼のモデル雲量が高いことを示します。";
  if(key==="lowest_level_substitution_share")return "高度が最下モデル面以下となり、その値を代用した割合です。観測の信頼度を示すものではありません。";
  if(key==="dry_weighted_model_cloud_fraction")return "降水量が 0.1 mm/h 未満の標本の雲量を、全有効標本数で割った寄与です。";
  if(key==="dsm_height_m")return "植生や構造物を含む DSM の高度（m）。立体の形と同じ元データです。";
  if(key==="mountain_class")return "元製品の Kapos 区分 1–6。0 は対象内の非山岳です。";
  if(key==="monthly_range_model_cloud_fraction")return "12 か月のモデル雲量平均の最大 − 最小。推定誤差や信頼区間ではありません。";
  return "モデル雲量（0–1）を山の表面の高さで評価した値です。地上の霧発生確率として校正していません。";
}
function pointRecord(){
  const p=product(),v={};DATA.metric_order.forEach(key=>v[key]=p.values[key][selected]);
  return {tile_id:p.tile_id,label:p.label,row:p.row[selected],col:p.col[selected],longitude:p.lon[selected],
    latitude:p.lat[selected],dsm_height_m:p.height_m[selected],source_period:DATA.source_period,
    values:v,definitions:p.definitions,metadata:p.metadata,source_manifest_sha256:p.source_manifest_sha256,
    source_npz_sha256:p.source_npz_sha256,selection:"Actual source pixel centre retained by display decimation."};
}
function marker2d(){
  const p=product();return {type:"scattergl",mode:"markers",x:[p.x_km[selected]],y:[p.y_km[selected]],
    marker:{size:12,color:"#fff",line:{width:2,color:"#142f2a"}},hoverinfo:"skip",showlegend:false};
}
function marker3d(){
  const p=product();return {type:"scatter3d",mode:"markers",x:[p.x_km[selected]],y:[p.y_km[selected]],
    z:[p.height_m[selected]/1000],marker:{size:4,color:"#fff",line:{width:2,color:"#142f2a"}},
    hoverinfo:"skip",showlegend:false};
}
async function pointPanel(){
  const p=product(),key=metricSelect.value;
  el("point-location").textContent=p.lon[selected].toFixed(6)+"°E / "+p.lat[selected].toFixed(6)+"°N";
  el("point-metric-label").textContent=titles[key]+(key==="dsm_height_m"?" (m)":"");
  el("point-metric-value").textContent=show(p.values[key][selected],key==="mountain_class"?0:key==="dsm_height_m"?1:6);
  el("point-height").textContent=show(p.height_m[selected],1)+" m";
  el("point-class").textContent=p.mountain_class[selected]?"K"+p.mountain_class[selected]:"非山岳";
  el("point-pixel").textContent="元ラスターの行 "+p.row[selected]+" / 列 "+p.col[selected]+"（0 始まり）";
  document.body.dataset.viewerSourceRow=String(p.row[selected]);
  document.body.dataset.viewerSourceCol=String(p.col[selected]);
  const monthly=MONTHS.map(key=>p.values[key][selected]);
  await Plotly.react("season-chart",[{type:"scatter",mode:"lines+markers",x:Array.from({length:12},(_,i)=>i+1),
    y:monthly,connectgaps:false,line:{color:"#176e64",width:2},marker:{size:6},
    hovertemplate:"%{x}月<br>モデル雲量 %{y:.6f}<extra></extra>"}],
    {margin:{l:56,r:25,t:14,b:45},paper_bgcolor:"#fff",plot_bgcolor:"#fff",
    xaxis:{title:{text:"月"},tickmode:"linear",dtick:1,range:[.5,12.5]},
    yaxis:{title:{text:"モデル雲量"},range:DATA.colour_limits.cloud,gridcolor:"#e8eeeb"},font:{family:fontFamily,color:"#163630",size:11},
    showlegend:false},config);
}
async function selectPoint(vertex){
  if(!Number.isInteger(vertex)||vertex<0||vertex>=product().row.length)return;
  selected=vertex;
  const m2=marker2d(),m3=marker3d();
  await Promise.all([Plotly.restyle("map-chart",{x:m2.x.map(x=>[x]),y:m2.y.map(y=>[y])},[2]),
    Plotly.restyle("terrain-chart",{x:m3.x.map(x=>[x]),y:m3.y.map(y=>[y]),z:m3.z.map(z=>[z])},[2]),pointPanel()]);
}
function handleClick(event){
  if(!event.points||!event.points.length)return;
  const datum=event.points[0].customdata;
  const vertex=Array.isArray(datum)?datum[0]:datum;
  if(Number.isInteger(vertex))selectPoint(vertex);
}
async function draw(){
  const p=product(),key=metricSelect.value,only=el("mountains-only").checked,c=colour(key);
  const exag=Number(el("vertical-scale").value);
  el("vertical-value").textContent=exag.toFixed(1)+" 倍";
  el("display-info").textContent="表示："+p.display.stride_pixels+" 画素間隔・"+p.display.vertex_count.toLocaleString()+" 地点";
  el("metric-meaning").textContent=meaning(key);
  el("sampling-note").textContent="元格子は "+p.display.source_spacing_arcsec[0].toFixed(2)+" 秒角。表示は "+
    p.display.sample_spacing_arcsec[0].toFixed(2)+" 秒角間隔の元画素中心を選び、平均化していません。";
  el("provenance").textContent=JSON.stringify({tile:p.tile_id,source_period:DATA.source_period,
    origin_lon:p.display.origin_lon,origin_lat:p.display.origin_lat,source_grid:p.source_grid,
    source_manifest_sha256:p.source_manifest_sha256,source_npz_sha256:p.source_npz_sha256,
    model_version:p.metadata.model_version,provenance:p.metadata.provenance,display:p.display},null,2);
  const colorIndices=[],greyIndices=[];
  for(let v=0;v<p.row.length;v++)((!only||p.mountain_class[v]>0)&&finite(p.values[key][v])?colorIndices:greyIndices).push(v);
  const hover=v=>[v,p.lon[v],p.lat[v],p.height_m[v],p.values[key][v]];
  const markerSize=Math.max(3,Math.min(7,430/Math.max.apply(null,p.display.sample_grid_shape)));
  const trace=(ids,grey)=>({type:"scattergl",mode:"markers",x:ids.map(v=>p.x_km[v]),y:ids.map(v=>p.y_km[v]),
    customdata:ids.map(hover),marker:grey?{size:markerSize,color:"#c7d2cc"}:
      {size:markerSize,color:ids.map(v=>p.values[key][v]),colorscale:c.scale,cmin:c.min,cmax:c.max,
       showscale:true,colorbar:{title:{text:c.title},thickness:12,len:.85,tickfont:{size:10}}},
    hovertemplate:"%{customdata[1]:.5f}°E / %{customdata[2]:.5f}°N<br>DSM %{customdata[3]:.1f} m"+
      (grey?"<br>色の対象外または指標欠測":"<br>値 %{customdata[4]:.6f}")+"<extra></extra>",showlegend:false});
  const common={paper_bgcolor:"#fff",plot_bgcolor:"#fff",font:{family:fontFamily,color:"#163630",size:11},
    margin:{l:48,r:48,t:12,b:44},showlegend:false,uirevision:p.tile_id};
  const mapLayout=Object.assign({},common,{xaxis:{title:{text:"東西 (km)"},zeroline:false},
    yaxis:{title:{text:"南北 (km)"},scaleanchor:"x",scaleratio:1,zeroline:false},hovermode:"closest"});
  const bad=new Set(p.invalid_cells[key]),fg={i:[],j:[],k:[]},bg={i:[],j:[],k:[]};
  p.cells.forEach((cell,index)=>{
    const target=(!only||cell[4])&&!bad.has(index)?fg:bg;
    target.i.push(cell[0],cell[1]);target.j.push(cell[2],cell[2]);target.k.push(cell[1],cell[3]);
  });
  const baseMesh={type:"mesh3d",x:p.x_km,y:p.y_km,z:p.height_m.map(z=>z/1000),flatshading:false,
    lighting:{ambient:.8,diffuse:.55,specular:.1},lightposition:{x:100,y:200,z:300},showlegend:false};
  // Empty face arrays can trigger automatic triangulation. Hide empty meshes.
  const greyMesh=Object.assign({},baseMesh,bg,{color:"#c7d2cc",hoverinfo:"skip",showscale:false,visible:bg.i.length>0});
  const colourMesh=Object.assign({},baseMesh,fg,{intensity:p.values[key],intensitymode:"vertex",
    colorscale:c.scale,cmin:c.min,cmax:c.max,showscale:false,visible:fg.i.length>0,customdata:p.row.map((_,v)=>hover(v)),
    hovertemplate:"%{customdata[1]:.5f}°E / %{customdata[2]:.5f}°N<br>DSM %{customdata[3]:.1f} m<br>値 %{customdata[4]:.6f}<extra></extra>"});
  const spanX=Math.max.apply(null,p.x_km)-Math.min.apply(null,p.x_km);
  const spanY=Math.max.apply(null,p.y_km)-Math.min.apply(null,p.y_km);
  const zmin=Math.min(0,Math.min.apply(null,p.height_m)/1000),zmax=Math.max(.001,Math.max.apply(null,p.height_m)/1000);
  const horizontal=Math.max(spanX,spanY,.001);
  // Move the initial camera closer without altering the physical axis scales.
  // Narrow panels need a little more distance to retain the terrain and axes.
  const narrowPanel=mobileLayout.matches||el("terrain-chart").clientWidth<500;
  const cameraDistance=narrowPanel?1.35:1;
  const cameraView=p.tile_id+(narrowPanel?"|narrow":"|wide");
  const terrainLayout=Object.assign({},common,{margin:{l:5,r:5,t:0,b:10},scene:{
    xaxis:{title:{text:"東西 (km)"}},yaxis:{title:{text:"南北 (km)"}},
    zaxis:{title:{text:"DSM 高度 (km)"},range:[zmin,zmax]},
    aspectmode:"manual",aspectratio:{x:spanX/horizontal,y:spanY/horizontal,z:(zmax-zmin)/horizontal*exag},
    camera:{eye:{x:.9*cameraDistance,y:-1.15*cameraDistance,z:cameraDistance}},uirevision:p.tile_id}});
  await Promise.all([Plotly.react("map-chart",[trace(greyIndices,true),trace(colorIndices,false),marker2d()],mapLayout,config),
    Plotly.react("terrain-chart",[greyMesh,colourMesh,marker3d()],terrainLayout,config),pointPanel()]);
  // Reset only when the tile or panel size class changes; metric changes keep a user's rotation.
  // Plotly can retain an earlier camera across reactive layout changes, so set the new eye explicitly.
  if(cameraView!==lastCameraView){
    await Plotly.relayout("terrain-chart",{"scene.camera.eye":{x:.9*cameraDistance,y:-1.15*cameraDistance,z:cameraDistance}});
    lastCameraView=cameraView;
  }
  el("map-chart").removeAllListeners("plotly_click");el("map-chart").on("plotly_click",handleClick);
  el("terrain-chart").removeAllListeners("plotly_click");el("terrain-chart").on("plotly_click",handleClick);
}
async function render(){
  requested=true;if(rendering)return;rendering=true;
  document.body.dataset.viewerReady="false";el("status").textContent="描画しています。";
  try{
    while(requested){requested=false;await draw();}
    el("status").textContent="平面図の点から地点を選べます。灰色は色の対象外の地形または指標欠測です。";
    document.body.dataset.viewerReady="true";
    document.body.dataset.viewerRenderVersion=String(++renderVersion);
  }catch(error){el("status").textContent="描画できませんでした。WebGL 対応のブラウザで開いてください。 "+error.message;
    el("status").classList.add("error");document.body.dataset.viewerReady="error";
  }finally{rendering=false;}
}
DATA.products.forEach((p,i)=>{const option=document.createElement("option");option.value=i;option.textContent=p.label;tileSelect.appendChild(option);});
DATA.metric_order.forEach(key=>{const option=document.createElement("option");option.value=key;option.textContent=titles[key];metricSelect.appendChild(option);});
el("period").textContent=DATA.source_period.start_year+"–"+DATA.source_period.end_year+" 年";
selected=product().initial_vertex;
tileSelect.addEventListener("change",()=>{selected=product().initial_vertex;render();});
metricSelect.addEventListener("change",render);el("mountains-only").addEventListener("change",render);
el("vertical-scale").addEventListener("input",render);
mobileLayout.addEventListener("change",render);
el("download-point").addEventListener("click",()=>{
  const record=pointRecord(),blob=new Blob([JSON.stringify(record,null,2)],{type:"application/json"});
  const url=URL.createObjectURL(blob),link=document.createElement("a");link.href=url;
  link.download="kiri_"+record.tile_id+"_r"+record.row+"_c"+record.col+".json";
  link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
});
render();
})();
</script></body></html>'''


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--product", action="append", required=True)
    parser.add_argument("--label", action="append", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-dimension", type=int, default=160)
    args = parser.parse_args()
    receipt = build_viewer(args.product, args.label, args.output, args.max_dimension)
    print(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False))
