import numpy as np
import pandas as pd

from scripts.mountain_truth import fog_days_table, isd_frame, judge_isd, parse_value, parse_viewpoints


def test_viewpoints():
    html = ("<area onmouseover=\"javascript:viewPoint('s','47751','伊吹山','イブキヤマ','35','25.0','136','24.4','1376.8',"
            "'1','1','1','1','1','2001','9','30','','','','','');\">"
            "<area onmouseover=\"javascript:viewPoint('a','1234','x','y','35','1','136','1','10');\">")
    s = parse_viewpoints(html)
    assert len(s) == 1 and s[0]["block_no"] == 47751 and s[0]["elev"] == 1376.8
    assert abs(s[0]["lat"] - (35 + 25 / 60)) < 1e-9 and s[0]["end_year"] == 2001


def test_fog_table_spans():
    html = """<table id="tablefix1">
    <tr><th rowspan="2">年</th><th colspan="2">日数</th><th rowspan="2">雷</th></tr>
    <tr><th>雪</th><th>霧</th></tr>
    <tr><td><a>1991</a></td><td>3</td><td>212 )</td><td>5</td></tr>
    <tr><td>1992</td><td>4</td><td>100 ]</td><td>5</td></tr>
    <tr><td>1993</td><td>4</td><td>///</td><td>5</td></tr></table>"""
    t = fog_days_table(html)
    assert list(t.year) == [1991, 1992, 1993]
    assert t.fog_days.iloc[0] == 212 and t.flag.iloc[0] == ")"
    assert t.flag.iloc[1] == "]" and np.isnan(t.fog_days.iloc[2])
    assert parse_value("17") == (17.0, "")


def test_isd_frame_and_judge():
    a = pd.DataFrame(dict(
        DATE=["2020-01-01T00:00:00", "2020-01-01T00:20:00", "2020-01-01T01:00:00", "2020-01-01T02:00:00"],
        REPORT_TYPE=["FM-12", "FM-15", "FM-12", "FM-12"],
        VIS=["000200,1,N,1", "999999,9,9,9", "010000,1,N,1", "000500,2,N,1"],
        MW1=["45,1", "", "02,1", "45,1"],
        TMP=["+0050,1", "+0050,1", "+0100,1", "+9999,9"],
        DEW=["+0050,1", "+0040,1", "+0000,1", "+9999,9"]))
    f = isd_frame(a)
    assert len(f) == 3
    assert f.fog.tolist() == [True, False, False]      # third hour has suspect visibility
    assert abs(f.rh.iloc[0] - 100) < 1e-6 and np.isnan(f.rh.iloc[2])
    st = pd.DataFrame(dict(sid=["1", "2"], name=["a", "b"], ctry=["TW", "JA"], elev=[2400.0, 300.0]))
    yrs = pd.DataFrame(dict(sid=["1"] * 3 + ["2"] * 3, year=[2016, 2017, 2018] * 2, vis=[2000] * 6, wx=[1500] * 6,
                            manual_wx=[0] * 6, rh=[3000] * 6, fog=[100] * 6, rh98=[10] * 6, synop=[0] * 6,
                            metar=[0] * 6, lowvis=[20] * 6, lowvis_wx=[15] * 6))
    rel = pd.DataFrame(dict(src=["isd", "isd"], key=["1", "2"], dem=[0, 0], dem_min5=[1000.0, 250.0],
                            dem_max5=[0, 0], dem_mean5=[0, 0]))
    j = judge_isd(st, yrs, rel)
    assert j.usable_vis.tolist() == [True, False]
    assert j.usable_vis_a1.tolist() == [True, False] and j.contact.tolist() == [True, False]
