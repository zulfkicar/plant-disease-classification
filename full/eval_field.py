# Run after train.py; model selection is already complete before either holdout.
import collections,io,hashlib,zipfile,cv2
import numpy as np
from pathlib import Path
docmap={'Apple Scab Leaf':0,'Apple leaf':3,'Apple rust leaf':2,'Bell_pepper leaf':19,'Bell_pepper leaf spot':18,
    'Blueberry leaf':4,'Cherry leaf':6,'Corn Gray leaf spot':7,'Corn leaf blight':9,'Corn rust leaf':8,
    'Peach leaf':17,'Potato leaf early blight':20,'Potato leaf late blight':21,'Raspberry leaf':23,
    'Soyabean leaf':24,'Squash Powdery mildew leaf':25,'Strawberry leaf':27,'Tomato Early blight leaf':29,
    'Tomato Septoria leaf spot':32,'Tomato leaf':37,'Tomato leaf bacterial spot':28,'Tomato leaf late blight':30,
    'Tomato leaf mosaic virus':36,'Tomato leaf yellow virus':35,'Tomato mold leaf':31,'Tomato two spotted spider mites leaf':33,
    'grape leaf':14,'grape leaf black rot':11}
clear={0,7,20,21,25,29,32,28,30,36,31,33,11}
def field_rgb(buf):
    im=cv2.imdecode(np.frombuffer(buf,np.uint8),cv2.IMREAD_COLOR)
    if im is None:return None
    return cv2.cvtColor(cv2.resize(im,(128,128),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
assert len(history)==16
models={}
for key in ['Scratch','ResNet18']:
    net=build(key,False)
    net.load_state_dict(torch.load(key+'.pt',weights_only=True))
    models[key]=net.eval()
ids_test=te.cpu().numpy()
meta_rows=[('PlantVillage',g['files'][i],g['labels'][i],True) for i in ids_test]
pred={k:[predict(net,X,te).cpu().numpy()] for k,net in models.items()}
seen=set(g['hashes']); dropped=collections.Counter()
examples=[];indices=[];taken=collections.Counter()
def sample(im,idx):
    src,_,cat,_=meta_rows[idx]
    if taken[src,cat]<8:
        examples.append(im);indices.append(idx);taken[src,cat]+=1
for i,im in enumerate(X[te].cpu().numpy()):sample(im,i)
def flush_images(batch):
    if not batch:return
    data=torch.tensor(np.stack(batch),device=device)
    for k,net in models.items():pred[k].append(predict(net,data,torch.arange(len(data),device=device)).cpu().numpy())
    batch.clear()
def external(archive,src,category=None):
    batch=[]
    with zipfile.ZipFile(archive) as z:
        for f in sorted(z.namelist()):
            if src=='PlantDoc' and (len(f.split('/'))!=4 or f.split('/')[1] not in ('train','test')):continue
            if not f.lower().endswith(('.png','.jpeg','.jpg','.webp','.bmp')) or '__MACOSX' in f:continue
            label=category if category is not None else docmap[Path(f).parent.name]
            im=field_rgb(z.read(f))
            if im is None:dropped[src+' unreadable']+=1;continue
            code=hashlib.sha256(im.tobytes()).hexdigest()
            if code in seen:dropped[src+' duplicate']+=1;continue
            seen.add(code)
            meta_rows.append((src,code,label,src=='Mbeya' or label in clear))
            if len(meta_rows)%5000==0:print('processed',len(meta_rows),flush=True)
            sample(im,len(meta_rows)-1)
            batch.append(im)
            if len(batch)>=256:flush_images(batch)
    flush_images(batch)
    print(archive,len(meta_rows),dropped,flush=True)
def report():
    src,keys,truth,strict=map(np.array,zip(*meta_rows))
    result={k:np.concatenate(p) for k,p in pred.items()}
    np.savez_compressed('out/results.npz',truth=truth,key=keys,source=src,strict=strict,images=examples,sample_idx=indices,**result)
    for s in sorted(set(src)):
        mask=src==s
        print(s,mask.sum(),[(k,round((v[mask].argmax(1)==truth[mask]).mean(),4)) for k,v in result.items()],flush=True)
    Path('out/dropped.json').write_text(json.dumps(dropped))
external('field.zip','PlantDoc')
report()
for key,label in [('earlyblt',20),('lateblt',21),('healthy',22)]:
    if Path(key+'.zip').exists():external(key+'.zip','Mbeya',label)
report()
