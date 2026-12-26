"""One small hourly request to the JMA download page (three stations, two days, five hours), plus its size limit."""
import re, requests, json, time
S = requests.Session(); S.headers["User-Agent"] = "kiri research (github.com/zuizui0223/kiri)"; B = "https://www.data.jma.go.jp/risk/obsdl/"
S.get(B + "index.php", timeout=60); x = S.get(B + "web/dist/top.bundle.js", timeout=60).text
print("OUT endpoints", sorted(set(re.findall(r'ea\+[`"]([^`"]+)', x))), re.findall(r"P0=(\d+)", x)[:2], re.findall(r"G0=(\d+)", x)[:2])
for w in ("gauge", "jikantaiList:", "Ym=\\[", "aggrgPeriod===\"9\"", "相対湿度"):
    for m in list(re.finditer(w, x))[-2:]: print("OUT ##", w, x[max(0, m.start() - 700):m.end() + 300].replace("\n", " "))
time.sleep(3)
for ep in ("top/element?aggrgPeriod=9&isTypeNumber=1", "top/element"):
    r = S.get(B + ep, timeout=60); print("OUT", ep, r.status_code, r.text[:200].replace("\n", " ")); time.sleep(3)
q = dict(stationNumList=json.dumps(["a0992", "a0393", "s47690"]), aggrgPeriod="9", elementNumList=json.dumps([["201", ""], ["101", ""], ["605", ""]]), interAnnualType="1", ymdList=json.dumps(["2025", "2025", "7", "7", "1", "2"]), option="[]", downloadFlag="true", rmkFlag="1", disconnectFlag="1", youbiFlag="0", fukenFlag="0", kijiFlag="0", csvFlag="1", jikantaiFlag="1", jikantaiList=json.dumps([8, 12]), ymdLiteral="1")
r = S.post(B + "show/table", data=q, timeout=120); print("OUT table", r.status_code, r.headers.get("Content-Disposition"), len(r.content)); print("OUT", r.content.decode("cp932", "replace")[:1800].replace("\n", "\nOUT "))
