"""Stage 30b: weather seen by eye every morning at 9 h at university forests of Kyushu (Takakuma, 542 m; printed reports) as fog truth that is not a photograph. list | show"""
import io, re, subprocess, sys, time
from pathlib import Path
import requests
U = "https://ir.kagoshima-u.ac.jp"; UA = {"User-Agent": "kiri research (github.com/zuizui0223/kiri)"}


def hits(q):
    o = []
    for p in range(1, 6):
        r = requests.get(f"{U}/api/records/", params=dict(q=q, size=100, page=p), headers=UA, timeout=90); time.sleep(2)
        if not r.ok: print("OUT api", r.status_code, r.text[:200]); break
        h = r.json().get("hits", {}).get("hits", []); o += h
        if len(h) < 100: break
    return o


def text(u, pages=None):
    r = requests.get(u, headers=UA, timeout=180); time.sleep(3)
    if not r.ok or r.content[:4] != b"%PDF": print("OUT no pdf", u, r.status_code, r.content[:60]); return ""
    Path("pdf").mkdir(exist_ok=True); f = Path("pdf") / (re.sub(r"\W+", "_", u)[-80:] + ".pdf"); f.write_bytes(r.content); return subprocess.run(["pdftotext", "-layout", str(f), "-"], capture_output=True, text=True).stdout


def list_():
    for q in ("高隈演習林気象報告", "高隈演習林 気象"):
        H = hits(q); print("OUT", q, len(H))
        for h in H:
            m = h.get("metadata", {}); s = str(m); t = m.get("title") or m.get("item_title"); f = sorted(set(re.findall(r"https?://ir\.kagoshima-u\.ac\.jp/record/\d+/files/[^'\"\s]+?\.pdf", s))); print("OUT", h.get("id"), str(t)[:90], f[:2])
    for u in sys.argv[2:]:
        t = text(u); print("OUT ====", u, len(t)); L = t.split("\n"); k = [i for i, l in enumerate(L) if re.search("霧|◉|天気", l)]; print("\n".join(L[:60])); print("OUT lines with weather", len(k)); i = next((i for i in k if i > 120), 0); print("\n".join(L[max(i - 5, 0):i + 75]))


def parse():
    """Daily weather at 9 h and mean humidity from the reports that hold real text."""
    import pandas as pd
    H = hits("高隈演習林気象報告"); R = []; F = {}
    for h in H:
        for u in sorted(set(re.findall(r"https?://ir\.kagoshima-u\.ac\.jp/record/\d+/files/[^'\"\s]+?\.pdf", str(h.get("metadata", {})))))[:1]: F[u] = h.get("id")
    for u in F:
        t = text(u); n0 = len(R); y = m = None
        for l in t.split("\n"):
            k = re.search(r"気\s*象\s*月\s*表\s*[（(]\s*(\d{4})\s*年\s*(\d{1,2})\s*月", l)
            if k: y, m = int(k[1]), int(k[2]); continue
            if re.search(r"気\s*象\s*年\s*表", l): y = m = None
            if y is None: continue
            k = re.match(r"^\s{0,8}(\d{1,2})\s+([^\s\d.\-])\s*(.*)$", l)
            if k and 1 <= int(k[1]) <= 31: q = re.findall(r"-?\d+\.\d", k[3]); R.append(dict(y=y, m=m, d=int(k[1]), w=k[2], rest=k[3][:60], u=F[u]))
        print("OUT", F[u], len(t), "rows", len(R) - n0, sorted({r["y"] for r in R[n0:]}), pd.Series([r["w"] for r in R[n0:]]).value_counts().to_dict(), flush=True)
    D = pd.DataFrame(R).drop_duplicates(["y", "m", "d"]); D.to_pickle("pdf/days.pkl"); n = D.groupby(["y", "m"]).size().unstack(); print("OUT days read\n" + n.fillna(0).astype(int).to_string()); print("OUT symbols by year\n" + D.groupby(["y", "w"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__": globals()[sys.argv[1]]()
