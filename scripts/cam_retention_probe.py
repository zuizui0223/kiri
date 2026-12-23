"""How far back does the JMA camera server keep frames right now? One camera, slow requests."""
import re, time, requests
from datetime import datetime, timedelta
BASE = "https://www.data.jma.go.jp/vois/data/obs"
UA = {"User-Agent": "kiri-research-fog/0.1 (github.com/zuizui0223/kiri; academic, low-rate)"}
for vc in (50201, 50501):
    html = requests.get(f"{BASE}/volcam/volcam.php?VC={vc}", headers=UA, timeout=40).text
    found = sorted(set(re.findall(r"camera/(\d+_[0-9A-Za-z]+)/(\d{14})\.jpg", html)))
    cam, stamps = found[0][0], [t for _, t in found]
    print("PAGE", vc, cam, len(stamps), stamps[0], stamps[-1], flush=True)
    t0 = datetime.strptime(stamps[0], "%Y%m%d%H%M%S")
    for back in (0, 2, 4, 10, 20, 30, 60, 120, 240, 360):
        t = t0 - timedelta(minutes=back)
        time.sleep(1.5)
        r = requests.get(f"{BASE}/camera/{cam}/{t:%Y%m%d%H%M}00.jpg", headers=UA, timeout=40)
        print("BACK", vc, back, f"{t:%H%M}", r.status_code, len(r.content), r.headers.get("Content-Type"), flush=True)
