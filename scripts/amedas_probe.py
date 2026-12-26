"""How the public download page of JMA works and what its notes say."""
import re, requests
S = requests.Session(); S.headers["User-Agent"] = "kiri research (github.com/zuizui0223/kiri)"; B = "https://www.data.jma.go.jp/risk/obsdl/"
r = S.get(B + "index.php", timeout=60); r.encoding = "utf-8"; print("OUT index", r.url, r.text[:3400].replace("\n", "\nOUT "))
r = S.get(B + "top/help2.html", timeout=60); r.encoding = "utf-8"; print("OUT help2", re.sub(r"\s+", " ", re.sub(r"<script.*?</script>|<style.*?</style>|<[^>]+>", " ", r.text, flags=re.S))[:6000])
r = S.post(B + "top/station", data=dict(pd="48"), timeout=60); r.encoding = "utf-8"; print("OUT station", re.sub(r"\s+", " ", r.text)[:1500]); i = r.text.find("菅平"); print("OUT", re.sub(r"\s+", " ", r.text[max(0, i - 900):i + 700]))
