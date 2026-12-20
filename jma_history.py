from urllib.parse import urljoin
import requests,bs4,io,zipfile,re,os
os.makedirs('out',exist_ok=True)
url='https://www.data.jma.go.jp/stats/mdrr/man/kansoku_gaiyou.html'
for a in bs4.BeautifulSoup(requests.get(url).content,'html.parser',from_encoding='utf-8').select('a[href]'):
 if '地点情報履歴' in a.get_text():
  link=urljoin(url,a['href']); print(link)
  blob=requests.get(link).content
  if blob.startswith(b'PK'):
   z=zipfile.ZipFile(io.BytesIO(blob));print(z.namelist()[:8]);blob=z.read(z.namelist()[0])
  print(blob[:120])
  s=blob.decode('cp932','replace')
  rows=[l for l in s.splitlines() if re.search('47627|47751|47894|47821|47818|伊吹山|剣山|阿蘇山|筑波山|雲仙岳',l)]
  print('\n'.join(rows)[:6000])
  open('out/hist.txt','w').write('\n'.join(rows))
  break