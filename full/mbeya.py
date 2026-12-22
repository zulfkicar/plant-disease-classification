import requests,hashlib,zipfile,concurrent.futures
from pathlib import Path
md5s={'earlyblt':'b548e41ecf600700d75ec51ac5bdd293','lateblt':'59f0e1dbe4a223bc7921e1766edd4f23','healthy':'06d7c7f1c0ef778bb8dd0dd4786ef57f'}
def fetch_mb(key):
    dest=Path(key+'.zip')
    if not dest.exists():
        with requests.get('https://zenodo.org/records/8286529/files/'+key+'.zip?download=1',stream=True,timeout=90) as r:
            print(key,r.status_code,flush=True)
            r.raise_for_status()
            with dest.with_suffix('.part').open('wb') as f:
                for buf in r.iter_content(1048576):f.write(buf)
            with dest.with_suffix('.part').open('rb') as f:
                assert hashlib.file_digest(f,'md5').hexdigest()==md5s[key]
            dest.with_suffix('.part').replace(dest)
    z=zipfile.ZipFile(dest)
    print(key,len(z.namelist()),z.namelist()[:2],flush=True)
with concurrent.futures.ThreadPoolExecutor(3) as pool:list(pool.map(fetch_mb,md5s))
