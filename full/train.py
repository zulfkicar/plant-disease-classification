import torch, numpy as np, time, json, os, hashlib, zipfile, platform
from pathlib import Path
import torchvision as tv
from torch import nn
import torch.nn.functional as F
torch.manual_seed(431)
torch.backends.cudnn.benchmark=True
device='cuda'
out=Path('out')
g=np.load(out/'groups.npz')
classes=g['classes'].tolist()
Y=torch.tensor(g['labels'],device=device)
X=torch.from_numpy(np.load('images.npy')).to(device)
tr,va,te=[torch.tensor(np.where(g['parts']==j)[0],device=device) for j in range(3)]
meta={'gpu':torch.cuda.get_device_name(),'torch':str(torch.__version__),'vision':str(tv.__version__),'profile':'ultra','split':[len(tr),len(va),len(te)],'seed':431}
print(meta,flush=True)
(out/'meta.json').write_text(json.dumps(meta))
mu=torch.tensor([.485,.456,.406],device=device)
sd=torch.tensor([.229,.224,.225],device=device)
def process(x,aug):
    x=x.float()/255
    if aug:
        x=torch.where(torch.rand((len(x),1,1,1),device=device)<.5,x.flip(2),x)
        x=torch.where(torch.rand((len(x),1,1,1),device=device)<.5,x.flip(1),x)
        x=(x*torch.empty(len(x),1,1,3,device=device).uniform_(.85,1.15)).clamp(0,1)
    return ((x-mu)/sd).permute(0,3,1,2)
def build(name,initialize):
    if name=='Scratch':
        blocks=[]
        channels=3
        for width in (32,64,128,192):
            blocks.extend([nn.Conv2d(channels,width,3,2,1,bias=False),nn.BatchNorm2d(width),nn.ReLU(),
                           nn.Conv2d(width,width,3,1,1,bias=False),nn.BatchNorm2d(width),nn.ReLU()])
            channels=width
        model=nn.Sequential(*blocks,nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(.2),nn.Linear(width,38))
    else:
        model=tv.models.resnet18(weights='DEFAULT' if initialize else None)
        model.fc=nn.Linear(model.fc.in_features,38)
    return model.to(device,memory_format=torch.channels_last)
@torch.inference_mode()
def predict(model,data,index):
    model.eval()
    return torch.cat([model(process(data[ix],False)) for ix in index.split(256)])
history=[]
for name,lr in [('Scratch',.002),('ResNet18',.0003)]:
    model=build(name,True)
    opt=torch.optim.AdamW(model.parameters(),lr=lr)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,8)
    scaler=torch.amp.GradScaler('cuda')
    best=-1
    for epoch in range(1,9):
        start=time.time()
        model.train()
        loss_sum=hits=0
        for ix in tr[torch.randperm(len(tr),device=device)].split(256):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda'):
                logits=model(process(X[ix],True))
                loss=F.cross_entropy(logits,Y[ix])
            scaler.scale(loss).backward()
            scaler.step(opt);scaler.update()
            loss_sum+=loss.detach()*len(ix)
            hits+=(logits.argmax(1)==Y[ix]).sum()
        val=predict(model,X,va)
        acc=(val.argmax(1)==Y[va]).float()
        score=float(torch.stack([acc[Y[va]==k].mean() for k in range(38)]).mean())
        row=dict(model=name,epoch=epoch,loss=float(loss_sum/len(tr)),accuracy=float(hits/len(tr)),
                 val_loss=float(F.cross_entropy(val,Y[va])),val_accuracy=float(acc.mean()),val_macro_recall=score,
                 lr=opt.param_groups[0]['lr'],seconds=time.time()-start)
        print(row,flush=True);history.append(row)
        if score>best:
            best=score
            torch.save(model.state_dict(),name+'.pt')
        schedule.step()
        (out/'history.json').write_text(json.dumps(history))
    del model,opt,schedule
print('BOTH FROZEN',flush=True)
