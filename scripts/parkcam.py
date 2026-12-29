"""National-park cameras of the Ministry of the Environment (Internet Nature Institute, PDL1.0) as a record of the height at which cloud cuts a slope."""
import re, sys, time
from pathlib import Path
import requests
B = "https://www.sizenken.biodic.go.jp/"; H = {"User-Agent": "kiri research (github.com/zuizui0223/kiri; one connection, slow)"}; PAUSE = 3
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


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
