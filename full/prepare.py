import json,hashlib,zipfile,requests,cv2,numpy as np,torch,os,time
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold
hf='https://huggingface.co/datasets/mohanty/PlantVillage/resolve/9e97599868962bd0079b8db4b7f1efa9185fa1e7/'
r=requests.get(hf+'leaf_grouping/leaf-map.json',timeout=60)
r.raise_for_status()
leafmap=r.json()
print(len(leafmap),list(leafmap.items())[:2])
cv2.setNumThreads(1)
def pixels(buf):
    a=cv2.imdecode(np.frombuffer(buf,np.uint8),cv2.IMREAD_COLOR)
    return cv2.cvtColor(cv2.resize(a,(128,128),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
def digest(a):return hashlib.sha256(a.tobytes()).hexdigest()
def leaf(name):
    stem=Path(name).stem.split('___')[-1].split('copy')[0].strip().lower()
    ids=leafmap.get(stem,[])
    if len(ids)==1:return str(ids[0])
    return next((str(i) for i in ids if name.split('/')[2] in str(i)),'unmapped:'+stem)
z=zipfile.ZipFile('pv.zip')
files=sorted(x for x in z.namelist() if x.startswith('raw/color/') and x.lower().endswith(('.jpg','.jpeg','.png')))
classes=sorted({x.split('/')[2] for x in files})
print(len(files),classes,flush=True)
assert len(classes)==38 and len(files)>=54000
X=np.empty((len(files),128,128,3),dtype=np.uint8)
ids=[];hashes=[];labels=[]
for i,f in enumerate(files):
    X[i]=pixels(z.read(f))
    ids.append(leaf(f));hashes.append(digest(X[i]));labels.append(classes.index(f.split('/')[2]))
    if i%10000==0: print('decoded',i,flush=True)
# Connected components keep exact input duplicates and mapped leaf IDs together.
parent={}
def root(k):
    while k in parent: k=parent[k]
    return k
for a,b in zip(ids,hashes):
    if root(a)!=root(b):parent[root(a)]=root(b)
groups=[root(a) for a in ids]
Y=np.array(labels)
from collections import defaultdict
by=defaultdict(list)
for idx,g in enumerate(groups):by[g].append(idx)
rng=np.random.default_rng(314)
parts=np.zeros(len(Y),int)
for k in range(38):
    pool=[g for g,ix in by.items() if Y[ix[0]]==k]
    rng.shuffle(pool)
    for j,g in enumerate(pool):
        parts[by[g]]=1+j%10 if j%10<2 else 0
print(len(set(groups)),sum(g.startswith('unmapped:') for g in ids),np.bincount(parts),flush=True)
for j in range(3):
    assert len(set(Y[parts==j]))==38
    assert not set(np.array(groups)[parts==j])&set(np.array(groups)[parts!=j])
Path('out').mkdir(exist_ok=True)
np.save('images.npy',X);np.savez('out/groups.npz',files=files,labels=Y,parts=parts,ids=ids,hashes=hashes,groups=groups,classes=classes)
print('ready',flush=True)
