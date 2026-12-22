import requests,hashlib,torch,zipfile
from pathlib import Path
print(torch.cuda.get_device_name(),flush=True)
hf='https://huggingface.co/datasets/mohanty/PlantVillage/resolve/9e97599868962bd0079b8db4b7f1efa9185fa1e7/'
def fetch(url,name):
    dest=Path(name)
    if not dest.is_file():
        with requests.get(url,stream=True,timeout=100) as r:
            print(name,r.status_code,flush=True)
            if r.status_code!=200:raise RuntimeError(r.status_code)
            with dest.with_suffix(".part").open("wb") as f:
                for chunk in r.iter_content(1048576):f.write(chunk)
            dest.with_suffix(".part").replace(dest)
    with dest.open("rb") as f: print(name,dest.stat().st_size,hashlib.file_digest(f,"sha256").hexdigest(),flush=True)
fetch(hf+'data.zip','pv.zip')
with open('pv.zip','rb') as f:
    assert hashlib.file_digest(f,'sha256').hexdigest()=='fba30c6a7965e49be94b47a62f8aff6cfb1c35c27f475f22092b56db41745e84'
fetch('https://codeload.github.com/pratikkayal/PlantDoc-Dataset/zip/5467f6012d78d1c446145d5f582da6096f852ae8','field.zip')
print(sorted({x.split('/')[2] for x in zipfile.ZipFile('field.zip').namelist() if len(x.split('/'))==4}))
