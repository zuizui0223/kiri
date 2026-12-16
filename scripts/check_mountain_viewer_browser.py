"""Exercise the combined cloud/terrain offline viewer in installed Chrome."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil


TERRAIN_INDICATORS = (
    "slope_deg", "aspect_deg", "gradient_supported",
    "tpi_500m", "tpi_z_500m", "neighbourhood_sd_500m",
    "neighbourhood_coverage_500m", "tile_window_complete_500m",
    "tpi_2000m", "tpi_z_2000m", "neighbourhood_sd_2000m",
    "neighbourhood_coverage_2000m", "tile_window_complete_2000m",
    "terrain_position_class", "mountain_common_mask", "terrain_analysis_mask",
)


def run(html, output, browser_path=None):
    from playwright.sync_api import sync_playwright

    html, output = Path(html).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    executable = browser_path or shutil.which("google-chrome") or shutil.which("chromium")
    if not executable:
        raise RuntimeError("An installed Chrome or Chromium executable is required")
    errors, remote_requests, checks = [], [], []
    receipt = {"status": "running", "html_name": html.name,
               "html_sha256": hashlib.sha256(html.read_bytes()).hexdigest(), "checks": checks}
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(
                executable_path=executable, headless=True,
                args=["--no-sandbox", "--enable-unsafe-swiftshader", "--disable-dev-shm-usage"],
            )
            context = browser.new_context(viewport={"width": 1440, "height": 1100},
                                          accept_downloads=True)

            def route(request):
                if request.request.url.startswith(("http://", "https://")):
                    remote_requests.append(request.request.url)
                    request.abort()
                else:
                    request.continue_()

            context.route("**/*", route)
            page = context.new_page()
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(html.as_uri(), wait_until="load", timeout=90000)

            def ready(previous=None):
                page.wait_for_function(
                    """previous => {
                        const d=document.body.dataset;
                        if(d.viewerReady==='error') throw new Error(document.getElementById('status').textContent);
                        return d.viewerReady==='true' && (previous===null || Number(d.viewerRenderVersion)>previous);
                    }""", arg=previous, timeout=90000)

            def version():
                return int(page.locator("body").get_attribute("data-viewer-render-version") or 0)

            def select(selector, value):
                previous = version()
                page.locator(selector).select_option(value)
                ready(previous)

            ready()
            payload_summary = page.evaluate("""() => {
                const d=JSON.parse(document.getElementById('kiri-data').textContent);
                return {tiles:d.products.map(p=>({tile:p.tile_id,vertices:p.row.length,cells:p.cells.length})),
                        metrics:d.metric_order.length,period:d.source_period,
                        metric_order:d.metric_order,groups:d.metric_groups,
                        optgroups:Array.from(document.querySelectorAll('#metric-select optgroup')).map(g=>({
                            label:g.label,metrics:Array.from(g.querySelectorAll('option')).map(o=>o.value)}))};
            }""")
            assert payload_summary["metrics"] == 37
            assert payload_summary["period"] == {"start_year": 2011, "end_year": 2020}
            assert all(p["cells"] > 0 for p in payload_summary["tiles"])
            assert set(TERRAIN_INDICATORS) <= set(payload_summary["metric_order"])
            assert {g["id"] for g in payload_summary["groups"]} == {"cloud", "terrain", "support"}
            assert payload_summary["optgroups"] == [
                {"label": g["label"], "metrics": g["metrics"]} for g in payload_summary["groups"]]
            assert sorted(k for g in payload_summary["groups"] for k in g["metrics"]) == sorted(
                payload_summary["metric_order"])
            metrics = [
                "annual_model_cloud_fraction", "monthly_model_cloud_fraction_06",
                "night_minus_day_model_cloud_fraction", "lowest_level_substitution_share",
                "dsm_height_m", "mountain_class",
                "slope_deg", "aspect_deg", "tpi_500m", "tpi_z_2000m",
                "terrain_position_class", "neighbourhood_coverage_2000m",
                "gradient_supported", "tile_window_complete_2000m", "terrain_analysis_mask",
            ]

            def current_value():
                return page.evaluate("""() => {
                    const d=JSON.parse(document.getElementById('kiri-data').textContent),
                          p=d.products[Number(document.getElementById('tile-select').value)],
                          key=document.getElementById('metric-select').value,
                          row=Number(document.body.dataset.viewerSourceRow),
                          col=Number(document.body.dataset.viewerSourceCol),
                          v=p.row.findIndex((r,i)=>r===row && p.col[i]===col),
                          g=document.getElementById('map-chart'),t=g.data[1],full=g._fullData[1],
                          mesh=document.getElementById('terrain-chart').data[1];
                    return {expected:p.values[key][v],height:p.height_m[v],
                            text:document.getElementById('point-metric-value').textContent,
                            coloured:t.x.length,
                            meshTriangles:mesh.i.length,meshFaceColours:mesh.facecolor?mesh.facecolor.length:null,
                            style:d.metric_styles[key],definition:p.definitions[key],
                            colourLimits:[t.marker.cmin,t.marker.cmax],colourScale:full.marker.colorscale,
                            seasonalValues:document.getElementById('season-chart').data[0].y,
                            expectedSeasonal:Array.from({length:12},(_,i)=>
                                p.values['monthly_model_cloud_fraction_'+String(i+1).padStart(2,'0')][v])};
                }""")

            def click_foreground_point():
                # Use the rendered axis transform to click an actual, finite source vertex.
                target = page.evaluate("""() => {
                    const g=document.getElementById('map-chart'), t=g.data[1],
                          k=Math.floor(t.x.length*.37), b=g.getBoundingClientRect();
                    if(!t.x.length) throw new Error('No finite foreground point to select');
                    return {vertex:t.customdata[k][0],x:b.left+g._fullLayout.xaxis._offset+g._fullLayout.xaxis.l2p(t.x[k]),
                            y:b.top+g._fullLayout.yaxis._offset+g._fullLayout.yaxis.l2p(t.y[k])};
                }""")
                expected = page.evaluate("""v => {
                    const d=JSON.parse(document.getElementById('kiri-data').textContent),
                          p=d.products[Number(document.getElementById('tile-select').value)];
                    return {row:p.row[v],col:p.col[v],height:p.height_m[v],
                            values:Object.fromEntries(d.metric_order.map(k=>[k,p.values[k][v]])),
                            definitions:p.definitions,indicator_sources:p.indicator_sources,
                            terrain_source:p.terrain_source,metadata_scope:p.metadata_scope,
                            source_period_scope:d.source_period_scope};
                }""", target["vertex"])
                page.mouse.click(target["x"], target["y"])
                page.wait_for_function("""p => Number(document.body.dataset.viewerSourceRow)===p.row &&
                    Number(document.body.dataset.viewerSourceCol)===p.col""", arg=expected, timeout=15000)
                return expected

            for tile_index in range(len(payload_summary["tiles"])):
                if str(tile_index) != page.locator("#tile-select").input_value():
                    select("#tile-select", str(tile_index))
                for metric in metrics:
                    if page.locator("#metric-select").input_value() != metric:
                        select("#metric-select", metric)
                    values = current_value()
                    if values["expected"] is None:
                        assert values["text"] == "欠測"
                        click_foreground_point()
                        values = current_value()
                    assert values["expected"] is not None
                    digits = values["style"]["digits"]
                    assert abs(float(values["text"]) - values["expected"]) <= .5001 * 10**(-digits)
                    assert values["coloured"] > 0 and values["meshTriangles"] > 0
                    assert values["colourLimits"] == values["style"]["limits"]
                    assert values["seasonalValues"] == values["expectedSeasonal"]
                    if metric in TERRAIN_INDICATORS:
                        assert values["definition"]["quantity_kind"] == "terrain_diagnostic"
                        assert values["definition"]["input_time_support"] == "static_terrain"
                    elif metric == "annual_model_cloud_fraction":
                        assert values["definition"]["quantity_kind"] == "model_cloud_fraction_diagnostic"
                        assert values["definition"]["input_time_support"] == "sampled_instants"
                    if metric == "aspect_deg":
                        assert values["colourLimits"] == [0, 360]
                        assert values["colourScale"][0][1] == values["colourScale"][-1][1]
                    elif metric in {"tpi_500m", "tpi_z_2000m"}:
                        lo, hi = values["colourLimits"]
                        assert lo < 0 < hi and abs(lo+hi) < 1e-12
                    elif metric in {"gradient_supported", "tile_window_complete_2000m", "terrain_analysis_mask"}:
                        assert values["colourLimits"] == [0, 1]
                    elif metric == "slope_deg":
                        assert values["colourLimits"][0] == 0 and values["colourLimits"][1] > 1
                    if metric in {"aspect_deg", "terrain_position_class", "mountain_class",
                                  "gradient_supported", "tile_window_complete_2000m", "terrain_analysis_mask"}:
                        assert values["meshFaceColours"] == values["meshTriangles"]
                    checks.append({"tile": tile_index, "metric": metric, "point_value_matches": True,
                                   "mesh_triangles": values["meshTriangles"],
                                   "colour_limits": values["colourLimits"],
                                   "quantity_kind": values["definition"].get("quantity_kind"),
                                   "input_time_support": values["definition"].get("input_time_support")})
                    if metric in {"terrain_position_class", "slope_deg", "aspect_deg"}:
                        page.screenshot(path=str(output / f"terrain_{tile_index}_{metric}.png"), full_page=True)

                select("#metric-select", "annual_model_cloud_fraction")
                expected = click_foreground_point()
                with page.expect_download() as download_info:
                    page.locator("#download-point").click()
                download_path = output / f"selected_point_{tile_index}.json"
                download_info.value.save_as(download_path)
                downloaded = json.loads(download_path.read_text())
                assert downloaded["row"] == expected["row"] and downloaded["col"] == expected["col"]
                assert downloaded["values"] == expected["values"]
                assert len(downloaded["values"]) == 37
                assert downloaded["dsm_height_m"] == expected["height"]
                assert downloaded["definitions"] == expected["definitions"]
                assert downloaded["indicator_sources"] == expected["indicator_sources"]
                assert downloaded["terrain_source"] == expected["terrain_source"]
                assert downloaded["metadata_scope"] == expected["metadata_scope"] == "sampled_cloud_product_source"
                assert downloaded["source_period_scope"] == expected["source_period_scope"]
                assert downloaded["terrain_source"]["metadata"]["quantity_kind"] == "terrain_diagnostic"
                assert downloaded["terrain_source"]["metadata"]["input_time_support"] == "static_terrain"
                for key in TERRAIN_INDICATORS:
                    assert downloaded["definitions"][key]["quantity_kind"] == "terrain_diagnostic"
                    assert downloaded["definitions"][key]["input_time_support"] == "static_terrain"
                    assert downloaded["indicator_sources"][key] == downloaded["definitions"][key]["source_id"]
                for key in ("terrain_npz_sha256", "terrain_report_sha256"):
                    assert len(downloaded["terrain_source"][key]) == 64
                checks.append({"tile": tile_index, "real_point_click_and_download": "passed",
                               "row": expected["row"], "col": expected["col"],
                               "downloaded_indicators": len(downloaded["values"]),
                               "terrain_definitions_and_provenance": "passed"})

                before = version()
                page.locator("#mountains-only").uncheck()
                ready(before)
                counts = page.evaluate("""() => ({grey:document.getElementById('map-chart').data[0].x.length,
                    coloured:document.getElementById('map-chart').data[1].x.length})""")
                assert counts["grey"] == 0
                assert page.evaluate("""() => document.getElementById('terrain-chart').data.slice(0,2)
                    .every(t=>t.i.length>0 || t.visible===false)""")
                before = version()
                page.locator("#mountains-only").check()
                ready(before)
                before = version()
                page.locator("#vertical-scale").evaluate("""element => {
                    element.value='4';
                    element.dispatchEvent(new Event('input',{bubbles:true}));
                }""")
                ready(before)
                assert "4.0" in page.locator("#vertical-value").inner_text()
                page.screenshot(path=str(output / f"desktop_{tile_index}.png"), full_page=True)
                checks.append({"tile": tile_index, "mountain_toggle": "passed",
                               "vertical_exaggeration": 4})

            page.set_viewport_size({"width": 390, "height": 844})
            select("#tile-select", "0")
            page.wait_for_function("document.documentElement.scrollWidth <= window.innerWidth + 2")
            assert page.locator("#tile-select").is_visible()
            assert page.locator("#metric-select").is_visible()
            mobile_camera = page.evaluate("""() => ({
                viewport_width:window.innerWidth,
                chart_width:document.getElementById('terrain-chart').clientWidth,
                eye:document.getElementById('terrain-chart')._fullLayout.scene.camera.eye
            })""")
            assert mobile_camera["viewport_width"] == 390
            for axis, expected_eye in {"x": 1.4, "y": -1.8, "z": 1.15}.items():
                assert abs(mobile_camera["eye"][axis] - expected_eye) < 1e-9, mobile_camera
            page.screenshot(path=str(output / "mobile.png"), full_page=True)
            assert not errors, errors
            assert not remote_requests, remote_requests
            receipt.update(status="passed", payload=payload_summary, javascript_errors=errors,
                           remote_asset_requests=remote_requests, mobile_horizontal_overflow=False,
                           browser_version=browser.version, mobile_camera=mobile_camera)
            browser.close()
    except Exception as exc:
        receipt.update(status="failed", error=str(exc), javascript_errors=errors,
                       remote_asset_requests=remote_requests)
        raise
    finally:
        (output / "browser_check.json").write_text(json.dumps(receipt, indent=2, allow_nan=False))
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--browser-path")
    args = parser.parse_args()
    print(json.dumps(run(args.html, args.output, args.browser_path), indent=2, allow_nan=False))
