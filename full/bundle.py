import zipfile,hashlib
from pathlib import Path
for key in ['Scratch','ResNet18']:
    with open(key+'.pt','rb') as f:print(key,hashlib.file_digest(f,'sha256').hexdigest())
with zipfile.ZipFile('report.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
    for f in sorted(Path('out').glob('*')):z.write(f)
print(Path('report.zip').stat().st_size)
