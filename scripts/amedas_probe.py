"""Find how the JMA download page asks for hourly tables, then try one small request."""
import re, requests, json
S = requests.Session(); S.headers["User-Agent"] = "kiri research (github.com/zuizui0223/kiri)"; B = "https://www.data.jma.go.jp/risk/obsdl/"
h = S.get(B + "index.php", timeout=60).text; js = re.findall(r'src="([^"]+top\.bun[^"]*)"', h); print("OUT", js, dict(S.cookies))
x = S.get("https://www.data.jma.go.jp" + js[0], timeout=60).text; print("OUT bundle", len(x))
for w in ("stationNumList", "elementNumList", "aggrgPeriod", "show/table", "downloadFlag", "ymdList", "上限", "fetch\\(", "top/element", "interAnnual", "rmkFlag", "PHPSESSID", "jikantai", "ymdLiteral"):
    for m in list(re.finditer(w, x))[:3]: print("OUT ##", w, x[max(0, m.start() - 220):m.end() + 380].replace("\n", " "))
