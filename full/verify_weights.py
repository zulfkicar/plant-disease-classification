"""Replay stratified saved examples with CPU checkpoint inference, without network."""
import ast
from pathlib import Path
import sys, numpy as np, torch
from torch import nn
import torchvision as tv

def verify(data):
    torch.set_num_threads(1)
    base=Path(__file__).parent
    g=np.load(data/'groups.npz')
    r=np.load(data/'results.npz')
    sample=r['sample_idx']
    images=r['images']
    assert images.shape[0]==len(sample)
    for name in ['Scratch','ResNet18']:
        model=build(name,False)
        model.load_state_dict(torch.load(base/(name+'.pt'),map_location='cpu',weights_only=True))
        model.eval()
        # Independent transform: RGB to NCHW, then normalise channels
        x=torch.tensor(images).permute(0,3,1,2).float().div(255)
        x=(x-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
        with torch.no_grad():
            y=torch.cat([model(b) for b in x.split(32)]).numpy()
        expected=r[name][sample]
        delta=np.abs(y-expected)
        print(name,len(y),'max abs logit diff',delta.max(),'agreement',np.mean(y.argmax(1)==expected.argmax(1)))
        np.testing.assert_allclose(y,expected,rtol=.001,atol=.001)
        for src in np.unique(r['source']):
            ix=r['source']==src
            print(src,ix.sum(),np.sum(r[name][ix].argmax(1)==r['truth'][ix]))
    assert len(g['classes'])==38

if __name__=='__main__':
    device='cpu'
    tree=ast.parse(Path(__file__).with_name('train.py').read_text())
    build_node=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='build')
    exec(compile(ast.Module(body=[build_node],type_ignores=[]),'train.py','exec'))
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'out')
