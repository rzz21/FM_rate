import sys,pathlib,re,json,urllib.request,concurrent.futures
sys.path.insert(0,'/tmp/fm_download_tools')
import gdown
p=pathlib.Path('/home/zhizhen/FM_rate/model_source/SWiT')
rows=[];seen={}
for line in (p/'README.md').read_text().splitlines():
 if line.startswith('| model_') and 'https' in line:
  name=line.split('|')[1].strip();url=re.search(r'\]\((https[^)]+)\)',line).group(1)
  rows.append(dict(name=name,url=url,dataset=line.split('|')[-2].strip()))
def get(r):
 dest=p/(r['name']+'.pth');url=r['url']
 try:
  if 'drive.google' in url:
   result=gdown.download(url,str(dest)+'.part',quiet=True)
   if not result:raise ValueError('gdown returned None')
  else:
   with urllib.request.urlopen(url,timeout=40) as src,open(str(dest)+'.part','wb') as out:
    if 'text/html' in src.headers.get('Content-Type',''):raise ValueError('HTML instead of weights')
    while chunk:=src.read(1024*1024):out.write(chunk)
  pathlib.Path(str(dest)+'.part').rename(dest)
  r.update(status='downloaded',bytes=dest.stat().st_size,file=dest.name)
 except Exception as e:r.update(status='failed',error=str(e))
 print(r['name'],r['status'],r.get('bytes',r.get('error')),flush=True)
 return r
unique=[]
for r in rows:
 if r['url'] in seen:r.update(status='alias',alias_of=seen[r['url']])
 else:seen[r['url']]=r['name'];unique.append(r)
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:list(ex.map(get,unique))
(p/'download_status.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False))
