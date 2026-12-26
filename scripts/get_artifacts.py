"""Fetch artifacts of earlier runs with one API call each. get_artifacts.py OUT_DIR RUN[,RUN] REGEX (each artifact goes to OUT_DIR/<name>). Waits when the hourly limit is reached."""
import io, json, os, re, sys, time, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests

H = {"Authorization": f"Bearer {os.environ['GH_TOKEN']}", "Accept": "application/vnd.github+json"}; API = f"https://api.github.com/repos/{os.environ['GITHUB_REPOSITORY']}/actions"


def get(url, **k):
    for _ in range(12):
        try: r = requests.get(url, headers=H, timeout=600, **k)
        except requests.RequestException: time.sleep(15); continue
        if r.status_code in (403, 429): w = max(30, min(3700, int(r.headers.get("x-ratelimit-reset", 0)) - time.time() + 10)) if r.headers.get("x-ratelimit-remaining") == "0" else int(r.headers.get("retry-after", 60)); print("OUT waiting", round(w), "s for the API limit", flush=True); time.sleep(w); continue
        if r.status_code >= 500: time.sleep(20); continue
        r.raise_for_status(); return r
    raise SystemExit("gave up " + url)


def listing(runs):
    if Path("ids/ids.json").exists(): return json.load(open("ids/ids.json"))
    o = {}
    for run in runs.split(","):
        p = 1
        while True:
            a = get(f"{API}/runs/{run}/artifacts", params=dict(per_page=100, page=p)).json()["artifacts"]; o.update({x["name"]: x["id"] for x in a if not x["expired"]}); p += 1
            if len(a) < 100: break
    return o


if __name__ == "__main__":
    if sys.argv[1] == "list": Path("ids").mkdir(exist_ok=True); o = listing(sys.argv[2]); json.dump(o, open("ids/ids.json", "w")); print("OUT artifacts", len(o)); sys.exit()
    out, runs, pat = sys.argv[1:4]; ids = {n: i for n, i in listing(runs).items() if re.fullmatch(pat, n)}
    def one(q): d = Path(out) / q[0]; d.mkdir(parents=True, exist_ok=True); zipfile.ZipFile(io.BytesIO(get(f"{API}/artifacts/{q[1]}/zip").content)).extractall(d)
    with ThreadPoolExecutor(3) as ex: list(ex.map(one, ids.items()))
    print("OUT fetched", len(ids), "of", pat)
