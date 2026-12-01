"""Fill identified live-blog and slideshow coverage gaps without mutating v2."""
import concurrent.futures,csv,gzip,hashlib,time,xml.etree.ElementTree as ET
from pathlib import Path
from datetime import datetime,timezone
import requests
from common import headline,label
ROOT=Path(__file__).resolve().parents[1];NS={'s':'http://www.sitemaps.org/schemas/sitemap/0.9'}
SOURCES={'FoxNews':('https://www.foxnews.com/sitemap.xml','liveblog'),'NBC':('https://www.nbcnews.com/sitemap/nbcnews/sitemap-index','slideshow')}
def run(outlet):
 root_url,kind=SOURCES[outlet];cache=ROOT/'data/cache';last=0
 session=requests.Session();session.headers['User-Agent']='CIS5190HeadlineHunters/1.0 (educational link collection)'
 def read(url):
  nonlocal last
  path=cache/(hashlib.sha256(url.encode()).hexdigest()+'.xml.gz')
  if path.exists():return ET.fromstring(gzip.decompress(path.read_bytes()))
  time.sleep(max(0,1.1-(time.monotonic()-last)));last=time.monotonic()
  response=session.get(url,timeout=45);response.raise_for_status();tree=ET.fromstring(response.content)
  path.write_bytes(gzip.compress(response.content));return tree
 tree=read(root_url);links=[e.findtext('s:loc',namespaces=NS) for e in tree.findall('s:sitemap',NS)]
 links=[u for u in links if kind in u];rows={};failures=[]
 for i,url in enumerate(links):
  try:
   tree=read(url)
   for e in tree.findall('s:url',NS):
    u=e.findtext('s:loc',namespaces=NS) or ''
    if label(u)==outlet and headline(u):rows[u]={'url':u,'source_sitemap':url,'lastmod':e.findtext('s:lastmod',default='',namespaces=NS),'collected_at':datetime.now(timezone.utc).isoformat()}
   if i%20==0:print(outlet,i,len(rows),flush=True)
  except (requests.RequestException,ET.ParseError) as error:failures.append((url,str(error)))
 out=ROOT/'data'/f'{outlet}_targeted.csv'
 with out.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['url','source_sitemap','lastmod','collected_at']);w.writeheader();w.writerows(rows.values())
 print('COMPLETE',outlet,len(rows),'failures',failures,flush=True)
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(run,SOURCES))
