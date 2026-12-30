"""National-park cameras of the Ministry of the Environment (Internet Nature Institute, PDL1.0) as a record of the height at which cloud cuts a slope."""
import re, sys, time
from pathlib import Path
import requests
B = "https://www.sizenken.biodic.go.jp/"; H = {"User-Agent": "kiri research (github.com/zuizui0223/kiri; one connection, slow)"}; PAUSE = 1
CAM = {58: "Nekodake", 59: "Kirishima", 60: "Yakushima", 101: "Mimata", 103: "Yakushima from Kuchinoerabu", 68: "Karasugasen", 85: "Norikura", 91: "Gassan", 80: "Bandai"}


def get(u, **k):
    time.sleep(PAUSE); return requests.get(u if u.startswith("http") else B + u, headers=H, timeout=60, **k)


def probe():
    """What the site allows and how its archive is addressed (a few pages only)."""
    r = get("robots.txt"); print("OUT robots", r.status_code, repr(r.text[:600])); strip = lambda t: re.sub(r"\s+", " ", re.sub(r"(?s)<(script|style).*?</\1>|<!--.*?-->", " ", t))  # noqa: E731
    for v in ("hour", "day", "mon", "year"):
        r = get(f"view_{v}.php?no=60"); r.encoding = r.apparent_encoding; t = strip(r.text); print("OUT ==", v, r.status_code, len(t)); print("OUT forms", re.findall(r"<(?:form|select|input|option)[^>]*>[^<]{0,20}", t)[:60]); print("OUT img", sorted(set(re.findall(r"camera_img/[^\"' ]+", t)))[:30]); print("OUT links", sorted(set(re.findall(r"view_[a-z]+\.php[^\"' ]*", t)))[:30])
    r = get("view_hour.php?no=60"); j = re.findall(r"(?s)<script[^>]*>(.*?)</script>", r.text); print("OUT js", [re.sub(r"\s+", " ", x)[:700] for x in j if "view" in x or "date" in x][:4])
    for n in CAM: r = get(f"view_new.php?no={n}"); r.encoding = r.apparent_encoding; t = strip(r.text); print("OUT cam", n, r.status_code, re.findall(r"camera_img/[^\"' ]+", t)[:2], re.findall(r"maps\.gsi\.go\.jp/[^\"' ]+", t)[:1], re.findall(r"画像取得日時[^<]{0,40}", t)[:1])


def probe2():
    """How the archive pages ask for past images."""
    for v in ("day", "mon", "year"):
        r = get(f"view_{v}.php?no=60"); r.encoding = "utf-8"; t = re.sub(r"(?s)<option.*?</option>|<head>.*?</head>", "", r.text); t = re.sub(r"\s+", " ", t); k = t.find("view_year.php"); print("OUT ==", v, len(t)); print("OUT", t[k:k + 5200]); print("OUT src", re.findall(r'<script[^>]*src="([^"]+)"', r.text))
    r = get("view_day.php?no=60"); r.encoding = "utf-8"
    for u in re.findall(r'<script[^>]*src="([^"]+)"', r.text):
        if "jquery" in u.lower() or "bootstrap" in u.lower() or "google" in u: continue
        q = get(u.lstrip("./") if not u.startswith("http") else u); print("OUT JS", u, len(q.text), re.sub(r"\s+", " ", q.text)[:2500])


def month(no, y, m, h):
    """Image addresses of one camera, one month, one hour (one page)."""
    r = get(f"view_day.php?no={no}&year={y}&mon={m}&hour={h}"); return sorted(set(re.findall(rf"camera_img/{no}_c/[^\"' )]+?\.jpg", r.text, re.I)))


def sample(nos=""):
    """How many years each camera has, and a contact sheet of a few images."""
    import io
    from PIL import Image, ImageDraw
    Path("pc").mkdir(exist_ok=True)
    for no, nm in ({int(v): "" for v in nos.split(",")} if nos else CAM).items():
        n = {}
        for y in (range(2010, 2027) if nos else (2003, 2006, 2009, 2012, 2015, 2018, 2021, 2024, 2026)): n[y] = month(no, y, 7, 12)
        print("OUT", no, nm, "July noon images", {y: len(v) for y, v in n.items()}, [v[0] for v in n.values() if v][:1], flush=True); ys = [y for y in n if len(n[y]) > 5]
        if not ys: continue
        U = [n[y][k] for y in ys[-3:] for k in (3, len(n[y]) // 2, -3)] + month(no, ys[-1], 11, 12)[4:7]; T = []
        for u in U[:12]:
            r = get(u)
            try: im = Image.open(io.BytesIO(r.content)).convert("RGB")
            except Exception: continue
            size = im.size; im.thumbnail((480, 480)); d = ImageDraw.Draw(im); d.text((4, 4), re.search(r"NCS(\d{10})|(\d{10})", u).group(0), fill=(255, 255, 0)); T.append(im)
        w, h = max(t.width for t in T), max(t.height for t in T); S = Image.new("RGB", (4 * w, 3 * h))
        for k, t in enumerate(T): S.paste(t, (k % 4 * w, k // 4 * h))
        S.save(f"pc/{no}.jpg", quality=80); print("OUT size", size, len(T), flush=True)
    Path("pc/SOURCE.txt").write_text("出典：「インターネット自然研究所 国立公園・野生生物ライブ映像」（環境省生物多様性センター）https://www.sizenken.biodic.go.jp/ を縮小・並べて作成（zuizui0223/kiri）\n")


YEARS = {83: range(2010, 2015), 98: range(2015, 2019), 97: range(2015, 2019), 92: range(2024, 2027), 100: range(2015, 2019), 99: range(2014, 2018), 74: range(2023, 2027), 93: range(2023, 2027), 117: range(2023, 2027), 126: range(2025, 2027), 68: range(2023, 2027), 85: range(2023, 2027), 91: range(2023, 2027), 80: range(2023, 2027), 60: range(2023, 2027), 58: range(2023, 2027), 59: range(2023, 2027), 101: range(2015, 2019)}


OLD = {58: range(2011, 2015)}


def collect(no, old=""):
    """Every third day at 9, 12, 15 h (and 6, 18 h in May-August), one connection (docs/CLOUDLINE_PLAN.md)."""
    import io
    from PIL import Image
    no = int(no); P = Path(f"pc/{no}"); P.mkdir(parents=True, exist_ok=True); t0 = time.time(); bad = n = 0; log = []
    for y in (OLD if old else YEARS)[no]:
        for m in (range(5, 11) if no in (74, 93, 117, 126, 100, 99, 98, 97, 92, 83) else range(1, 13)):
            for h in ((6, 9, 12, 15, 18) if 5 <= m <= 8 else (9, 12, 15)):
                try: U = month(no, y, m, h)
                except requests.RequestException: bad += 1; time.sleep(20); continue
                D = {}
                for u in U:
                    k = re.search(r"/(\d{4})/(\d\d)/(\d\d)/\D*(\d{12})", u)
                    if k and int(k[1]) == y and int(k[2]) == m and int(k[3]) % 3 == 1 and int(k[4][8:10]) == h: D.setdefault(k[3], (k[4], u))
                for d, (ts, u) in sorted(D.items()):
                    if time.time() - t0 > 5.3 * 3600 or bad > 60: break
                    try: r = get(u); im = Image.open(io.BytesIO(r.content)).convert("RGB")
                    except Exception: bad += 1; time.sleep(5); continue
                    log.append((ts, *im.size)); im = im.resize((960, round(960 * im.size[1] / im.size[0])), Image.LANCZOS); im.save(P / f"{ts}.jpg", quality=88); n += 1
        print("OUT", no, y, "images", n, "failed", bad, "minutes %.0f" % ((time.time() - t0) / 60), flush=True)
    import collections; print("OUT sizes", collections.Counter((a[0][:4], a[1], a[2]) for a in log)); (P / "sizes.txt").write_text("\n".join(",".join(map(str, a)) for a in log))


def positions():
    """Map marks of the cameras as the pages of the Ministry show them; kept in an Actions artifact, not in Git."""
    import json
    o = {}
    for n in YEARS:
        t = get(f"view_new.php?no={n}").text; m = re.search(r"maps\.gsi\.go\.jp/[^\"']*?#?\d+/([\d.]+)/([\d.]+)", t) or re.search(r"(?:ll|q|center|@)=?(3\d\.\d+|4\d\.\d+),\s*(1[234]\d\.\d+)", t)
        if m: o[n] = [float(v) for v in m.groups()]
        else: print("OUT no map mark", n, [re.sub(r"[\d.]{6,}", "#", u)[:90] for u in re.findall(r"href=\"([^\"]*map[^\"]*)\"", t)][:4])
    Path("campos").mkdir(exist_ok=True); Path("campos/campos.json").write_text(json.dumps(o)); print("OUT positions", len(o), sorted(o)); return o


def dem(only=""):
    """10 m elevation (GSI tiles, zoom 14) within about 9 km of each camera."""
    import io, math
    import numpy as np
    from PIL import Image
    Path("pd").mkdir(exist_ok=True)
    for no, (la, lo) in {126: (36.49, 138.52), **positions()}.items():                                # 126 has no map mark: the middle of the village, only to cut out the terrain
        if only and str(no) not in only.split(","): continue
        f = lambda a, o: ((o + 180) / 360 * 2 ** 14, (1 - math.asinh(math.tan(math.radians(a))) / math.pi) / 2 * 2 ** 14); d = .15 if no in (117, 126, 74) else .085; x0, y0 = map(int, f(la + d, lo - d / .85)); x1, y1 = map(int, f(la - d, lo + d / .85)); Z = np.full(((y1 - y0 + 1) * 256, (x1 - x0 + 1) * 256), np.nan, np.float32)  # noqa: E731
        for x in range(x0, x1 + 1):
            for y in range(y0, y1 + 1):
                r = requests.get(f"https://cyberjapandata.gsi.go.jp/xyz/dem_png/14/{x}/{y}.png", timeout=60); time.sleep(.2)
                if r.status_code != 200: continue
                a = np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB")).astype(np.int64); v = a[..., 0] * 65536 + a[..., 1] * 256 + a[..., 2]; Z[(y - y0) * 256:(y - y0 + 1) * 256, (x - x0) * 256:(x - x0 + 1) * 256] = np.where(v == 2 ** 23, np.nan, np.where(v < 2 ** 23, v, v - 2 ** 24) * .01)
        np.savez_compressed(f"pd/dem{no}.npz", z=np.nan_to_num(Z * 10, nan=-9999).astype(np.int16), x0=x0, y0=y0); print("OUT dem", no, Z.shape, "max %.0f" % np.nanmax(Z), "missing %.3f" % np.isnan(Z).mean(), flush=True)
    Path("pd/DEM_SOURCE.txt").write_text("国土地理院 標高タイル（基盤地図情報数値標高モデル10 m）を加工して作成（zuizui0223/kiri）\n")


def catalog():
    """Every camera of the site: name, map mark present or not, and three noon pictures, to choose by the view alone."""
    import io, json
    from PIL import Image, ImageDraw
    Path("pc").mkdir(exist_ok=True); r = get("index.php"); r.encoding = "utf-8"; t = r.text; ids = sorted({int(v) for v in re.findall(r"view(?:_new)?\.php\?no=(\d+)", t)})
    for u in ("map.php", "list.php", "view_list.php", "camera_list.php"):
        q = get(u)
        if q.status_code == 200: ids = sorted(set(ids) | {int(v) for v in re.findall(r"no=(\d+)", q.text)})
    r = get("view_new.php?no=60"); r.encoding = "utf-8"; ids = sorted(set(ids) | {int(v) for v in re.findall(r"no=(\d+)", r.text)}); print("OUT ids", len(ids), ids, flush=True); T = []
    for n in ids:
        r = get(f"view_new.php?no={n}"); r.encoding = "utf-8"; nm = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", (re.findall(r"(?s)<title>(.*?)</title>", r.text) or [""])[0])).strip(); h = [re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", v)).strip()[:60] for v in re.findall(r"(?s)<h[1-3][^>]*>(.*?)</h[1-3]>", r.text)][:4]; k = 0
        for y, m, d in ((2025, 10, 10), (2025, 5, 18), (2024, 10, 24), (2018, 10, 12)):
            U = month(n, y, m, 12)
            if not U or k >= 3: continue
            try: im = Image.open(io.BytesIO(get(U[min(d, len(U)) - 1]).content)).convert("RGB")
            except Exception: continue
            im.thumbnail((320, 240)); ImageDraw.Draw(im).text((4, 4), f"{n}  {y}-{m}", fill=(255, 255, 0)); T.append((n, k, im)); k += 1
        print("OUT cam", n, nm[:60], h, "pictures", k, flush=True)
    N = sorted({n for n, _, _ in T}); P = 10
    for p in range(0, len(N), P):
        S = Image.new("RGB", (1920, 242 * 5))
        for n, k, im in T:
            if n in N[p:p + P]: i = N[p:p + P].index(n); S.paste(im, (i % 2 * 960 + k * 320, i // 2 * 242))
        S.save(f"pc/catalog_{p // P}.jpg", quality=80)


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
