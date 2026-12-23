"""JMA volcano monitoring cameras in Kyushu as mountain cloud/fog truth.

JMA web content is reusable with attribution (政府標準利用規約・CC BY 4.0 compatible); source: 気象庁.

  discover - list Kyushu cameras (VC codes), latest image path, history mechanism, image size
  collect  - one frame per 10 min newer than the saved state (the page lists ~1 h at 2-min steps; missed
             bins are backfilled up to 12 h): metrics for each frame, a 480 px copy of the first frame each JST hour
"""
from __future__ import annotations

import argparse
import io
import json
import re
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

BASE = "https://www.data.jma.go.jp/vois/data/obs"
UA = {"User-Agent": "kiri-research-fog/0.1 (github.com/zuizui0223/kiri; academic, low-rate)"}
KYUSHU_VOLCANOES = range(501, 516)      # scanned in discovery; kept only if the page exists
JST = timezone(timedelta(hours=9))


def fetch(url: str, sleep: float = 0.5):
    time.sleep(sleep)
    try:
        r = requests.get(url, headers=UA, timeout=40)
        return r if r.status_code == 200 else None
    except Exception:  # noqa: BLE001
        return None


def page_info(vc: int) -> dict | None:
    r = fetch(f"{BASE}/volcam/volcam.php?VC={vc}")
    if r is None:
        return None
    html = r.content.decode("utf-8", "replace")
    m = re.search(r"camera/(\d+_[0-9A-Za-z]+)/(\d{14})\.jpg", html)
    title = re.search(r"<title>([^<]*)</title>", html)
    if m is None:
        return None
    refs = sorted(set(re.findall(r"""["']([^"']+\.(?:json|js|txt|csv|php)[^"']*)["']""", html)))
    return dict(vc=vc, title=title.group(1).strip() if title else "", cam=m.group(1), latest=m.group(2),
                n_jpg=len(set(re.findall(r"camera/\d+_[0-9A-Za-z]+/\d{14}\.jpg", html))), refs=" ".join(refs)[:600])


def metrics(img) -> dict:
    """Simple visibility proxies on a grayscale copy: brightness, contrast, edge density, dark channel."""
    a = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    g = a.mean(axis=2)
    gy, gx = np.gradient(g)
    edge = np.hypot(gx, gy)
    h = g.shape[0]
    top = slice(0, h // 2)                     # upper half: sky/ridge line in most volcano views
    dark = a.min(axis=2)
    return dict(mean=float(g.mean()), std=float(g.std()), edge=float(edge.mean()),
                edge_top=float(edge[top].mean()), std_top=float(g[top].std()),
                dark_channel=float(np.percentile(dark, 5)), sat=float((a.max(2) - a.min(2)).mean()))


def cmd_discover(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    idx = set()
    for u in (f"{BASE}/volcam/", f"{BASE}/volcam/index.php", f"{BASE}/volcam/volcam.php",
              "https://www.data.jma.go.jp/vois/data/fukuoka/volcam/volcam.html"):
        r = fetch(u)
        if r is not None:
            found = set(int(x) for x in re.findall(r"VC=(\d{5})", r.text))
            print("INDEX", u, len(found), flush=True)
            idx |= found
    cand = sorted({v for v in idx if 501 <= v // 100 <= 515} |
                  {v * 100 + k for v in KYUSHU_VOLCANOES for k in range(1, 13)})
    rows = []
    for vc in cand:
        i = page_info(vc)
        if i is None:
            continue
        r = fetch(f"{BASE}/camera/{i['cam']}/{i['latest']}.jpg")
        i["bytes"] = len(r.content) if r is not None else -1
        if r is not None:
            from PIL import Image
            im = Image.open(io.BytesIO(r.content))
            i["width"], i["height"] = im.size
        rows.append(i)
        print("CAM", json.dumps(i, ensure_ascii=False), flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(out / "cameras.csv", index=False)
    # history probe: do older frames at the same path exist?
    for i in rows[:3]:
        t = datetime.strptime(i["latest"], "%Y%m%d%H%M%S")
        for back in (10, 60, 360, 1440, 10080):
            for jitter in range(0, 10):
                tt = t - timedelta(minutes=back + jitter)
                r = fetch(f"{BASE}/camera/{i['cam']}/{tt:%Y%m%d%H%M}00.jpg", sleep=0.2)
                if r is not None:
                    print("HISTORY", i["cam"], back, f"{tt:%Y%m%d%H%M}", len(r.content), flush=True)
                    break
            else:
                print("HISTORY", i["cam"], back, "none", flush=True)


def frames_on_page(vc: int) -> tuple[str, list[str]] | None:
    r = fetch(f"{BASE}/volcam/volcam.php?VC={vc}")
    if r is None:
        return None
    found = re.findall(r"camera/(\d+_[0-9A-Za-z]+)/(\d{14})\.jpg", r.content.decode("utf-8", "replace"))
    if not found:
        return None
    return found[0][0], sorted({t for _, t in found})


def cmd_collect(out: Path, cams: Path, state_file: Path) -> None:
    """Frames newer than the saved state, one per 10 min; metrics for each, 480 px copy of the first frame each hour."""
    from PIL import Image
    out.mkdir(parents=True, exist_ok=True)
    state = json.loads(state_file.read_text()) if state_file.exists() else {}
    c = pd.read_csv(cams)
    now = datetime.now(JST)
    rows = []
    for i in c.itertuples():
        got = frames_on_page(int(i.vc))
        if got is None:
            rows.append(dict(vc=i.vc, cam=i.cam, fetched=now.isoformat(), status="page"))
            continue
        cam, stamps = got
        last = state.get(cam, "")
        hours_done = {last[:10]} if last else set()
        # The page lists ~1 h of frames every 2 min. Keep the first frame of each 10-min bin, and backfill
        # missed bins (cron delays) on the 2-min grid for up to 6 h; the server keeps frames for a few hours.
        want = {}
        for t in stamps:
            if t > last:
                want.setdefault(t[:11], t)
        if stamps and last:
            # Walk back from the oldest listed frame to the saved state (at most 12 h); stop after three
            # consecutive empty bins, which marks the end of what the server still keeps.
            t0 = datetime.strptime(stamps[0], "%Y%m%d%H%M%S")
            tl = max(datetime.strptime(last, "%Y%m%d%H%M%S"), t0 - timedelta(hours=12))
            b = t0.replace(minute=t0.minute - t0.minute % 10, second=0) - timedelta(minutes=10)
            empty = 0
            while b > tl and empty < 3:
                key = f"{b:%Y%m%d%H%M}"[:11]
                if key not in want:
                    found = False
                    for off in range(0, 10, 2):
                        cand = f"{b + timedelta(minutes=off):%Y%m%d%H%M}00"
                        r = fetch(f"{BASE}/camera/{cam}/{cand}.jpg", sleep=0.2)
                        if r is not None and len(r.content) >= 2000:
                            want[key] = cand
                            found = True
                            break
                    empty = 0 if found else empty + 1
                b -= timedelta(minutes=10)
        for ts in sorted(want.values()):
            r = fetch(f"{BASE}/camera/{cam}/{ts}.jpg", sleep=0.3)
            if r is None or len(r.content) < 2000:
                rows.append(dict(vc=i.vc, cam=cam, shot=ts, fetched=now.isoformat(), status="missing"))
                continue
            im = Image.open(io.BytesIO(r.content)).convert("RGB")
            row = dict(vc=i.vc, cam=cam, shot=ts, fetched=now.isoformat(), status="ok", bytes=len(r.content),
                       w=im.size[0], h=im.size[1], **metrics(im))
            if ts[:10] not in hours_done:              # first frame of each JST hour
                hours_done.add(ts[:10])
                small = im.copy()
                small.thumbnail((480, 480))
                d = out / "img" / cam / ts[:8]
                d.mkdir(parents=True, exist_ok=True)
                small.save(d / f"{ts}.jpg", quality=80)
                row["thumb"] = 1
            rows.append(row)
            state[cam] = max(state.get(cam, ""), ts)
    d = pd.DataFrame(rows)
    d.to_csv(out / f"metrics_{now:%Y%m%dT%H%M}.csv", index=False)
    state_file.parent.mkdir(parents=True, exist_ok=True)
    state_file.write_text(json.dumps(state, indent=0, sort_keys=True))
    ok = d[d.status == "ok"] if "status" in d else d
    print(f"frames ok {len(ok)}, thumbs {int(ok.get('thumb', pd.Series(dtype=float)).fillna(0).sum())}, "
          f"cameras {ok.cam.nunique() if len(ok) else 0}/{len(c)}, problems {len(d) - len(ok)}", flush=True)


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["discover", "collect"])
    p.add_argument("--out", type=Path, default=Path("out"))
    p.add_argument("--cams", type=Path, default=Path("data/kyushu_cameras.csv"))
    p.add_argument("--state", type=Path, default=Path("state/last.json"))
    a = p.parse_args(argv)
    cmd_discover(a.out) if a.cmd == "discover" else cmd_collect(a.out, a.cams, a.state)


if __name__ == "__main__":
    main()
