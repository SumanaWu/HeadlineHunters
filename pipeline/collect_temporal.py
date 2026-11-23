"""Collect a separate recent-news sample with explicit publication timestamps."""
import csv
from pathlib import Path
from datetime import datetime, timezone
import xml.etree.ElementTree as ET
import requests
from common import label,headline
ROOT=Path(__file__).resolve().parents[1]
NS={'s':'http://www.sitemaps.org/schemas/sitemap/0.9','n':'http://www.google.com/schemas/sitemap-news/0.9'}
urls=['https://www.foxnews.com/sitemap.xml?type=news','https://www.nbcnews.com/sitemap/nbcnews/sitemap-news']
rows=[]
for url in urls:
 response=requests.get(url,headers={'User-Agent':'CIS5190HeadlineHunters/1.0 (educational link collection)'},timeout=45)
 response.raise_for_status();root=ET.fromstring(response.content)
 for entry in root.findall('s:url',NS):
  link=entry.findtext('s:loc',namespaces=NS);published=entry.findtext('n:news/n:publication_date',namespaces=NS)
  if link and published and label(link) and headline(link):
   rows.append({'url':link,'published_at':published,'source_sitemap':url,'collected_at':datetime.now(timezone.utc).isoformat()})
with (ROOT/'data/recent_published.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=['url','published_at','source_sitemap','collected_at']);w.writeheader();w.writerows(rows)
print('Recent articles with publication timestamps:',len(rows))
