"""JMA volcano monitoring cameras in Kyushu as mountain cloud/fog truth.

JMA web content is reusable with attribution (政府標準利用規約・CC BY 4.0 compatible); source: 気象庁.

  discover - list Kyushu cameras (VC codes), latest image path, history mechanism, image size
  collect  - download the current (and any listed past) frames, store 480 px copies and metrics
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


def cmd_collect(out: Path, cams: Path) -> None:
    from PIL import Image
    out.mkdir(parents=True, exist_ok=True)
    c = pd.read_csv(cams)
    now = datetime.now(JST)
    rows = []
    for i in c.itertuples():
        info = page_info(int(i.vc))
        if info is None:
            rows.append(dict(vc=i.vc, cam=i.cam, fetched=now.isoformat(), status="page"))
            continue
        r = fetch(f"{BASE}/camera/{info['cam']}/{info['latest']}.jpg")
        if r is None:
            rows.append(dict(vc=i.vc, cam=info["cam"], shot=info["latest"], fetched=now.isoformat(), status="image"))
            continue
        im = Image.open(io.BytesIO(r.content))
        small = im.convert("RGB")
        small.thumbnail((480, 480))
        d = out / "img" / info["cam"]
        d.mkdir(parents=True, exist_ok=True)
        small.save(d / f"{info['latest']}.jpg", quality=80)
        rows.append(dict(vc=i.vc, cam=info["cam"], shot=info["latest"], fetched=now.isoformat(), status="ok",
                         w=im.size[0], h=im.size[1], **metrics(small)))
    pd.DataFrame(rows).to_csv(out / f"metrics_{now:%Y%m%dT%H%M}.csv", index=False)
    print(pd.DataFrame(rows)[["cam", "shot", "status"]].to_string(), flush=True)


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["discover", "collect"])
    p.add_argument("--out", type=Path, default=Path("out"))
    p.add_argument("--cams", type=Path, default=Path("data/kyushu_cameras.csv"))
    a = p.parse_args(argv)
    cmd_discover(a.out) if a.cmd == "discover" else cmd_collect(a.out, a.cams)


if __name__ == "__main__":
    main()
