# Requires duplicates.py and eval_field.py. Remove every confirmed cross-label file.
from collections import Counter
import hashlib,json,zipfile,numpy as np
from pathlib import Path
bad=set()
for rows in conflicts:
    seen_raw=set()
    for group,name in rows:
        with zipfile.ZipFile(group.split(':')[0]+'.zip') as h:buf=h.read(name)
        seen_raw.add(hashlib.sha256(buf).hexdigest())
    assert len(seen_raw)==1
    im=field_rgb(buf)
    if im is not None:bad.add(hashlib.sha256(im.tobytes()).hexdigest())
d=dict(np.load('out/results.npz'))
keep=~np.isin(d['key'],list(bad))
print('excluded',Counter(d['source'][~keep]),len(bad))
ids=d['sample_idx']
sel=keep[ids]
for name in ('truth','source','key','strict','Scratch','ResNet18'):d[name]=d[name][keep]
d['images']=d['images'][sel]
d['sample_idx']=(keep.cumsum()-1)[ids[sel]]
print('gallery',len(d['images']))
for s in np.unique(d['source']):
    ix=d['source']==s
    assert set(d['truth'][ix])==set(d['truth'][d['sample_idx'][ix[d['sample_idx']]]])
    print(s,ix.sum(),[(m,int((d[m][ix].argmax(1)==d['truth'][ix]).sum())) for m in ('Scratch','ResNet18')])
np.savez_compressed('out/results.npz',**d)
summary['excluded_input_keys']=sorted(bad)
Path('out/archive_check.json').write_text(json.dumps(summary))

