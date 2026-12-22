"""Notebook source. Run python -B build_analysis.py beside the saved outputs."""
# %% markdown
r"""
# Plant Disease Classification Across Laboratory and Field Images

**Group Project · AI-319 Computer Vision**

**Members:** Muhammad Zulfiqar Ali, Hamza Hasan Ellahie, Muhammad Musa

## Introduction

**Multi-crop classification with a convolutional network trained from scratch and a fine-tuned ResNet-18**

In our computer vision project, we studied how well convolutional neural networks (CNNs) trained on laboratory photographs identify crops and leaf conditions in less controlled settings. Each of the 38 PlantVillage labels specifies both a crop and a condition. A wrong prediction can therefore reflect a failure to recognise the crop even when the objective is disease detection.

We used 54,305 PlantVillage photographs spanning 14 crops to compare a CNN trained from scratch with a fine-tuned ResNet-18. We evaluated both networks on held-out PlantVillage images, PlantDoc web photographs and potato field photographs from Mbeya, Tanzania. We separated crop errors from condition errors and examined [individual predictions](#Examples-of-hits-and-misses) to interpret the differences between collections.
"""
# %% code
from pathlib import Path
from io import BytesIO
from collections import Counter
import ast, hashlib, json, textwrap
import numpy as np
from IPython.display import display, Image, Markdown
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter
from scipy.stats import binomtest

out = Path("out")
models = ("Scratch", "ResNet18")
colors = ("#b64a20", "#00685d")
ink = "#172f42"
K = 38
def draw(fig, dpi=104):
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", pad_inches=.14)
    display(Image(data=buf.getvalue()))

def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()

def load_npz(name):
    with np.load(out/name, allow_pickle=False) as archive:
        return {k: archive[k] for k in archive.files}

g = load_npz("groups.npz")
data = load_npz("results.npz")
if "images" not in data:
    photos = load_npz("photos.npz")
    assert np.array_equal(photos["sample_idx"], data["sample_idx"])
    data["images"] = photos["images"]
history = json.loads((out/"history.json").read_text())
meta = json.loads((out/"meta.json").read_text())
classes = g["classes"].astype(str)
label = g["labels"].astype(int)
part = g["parts"]
group = g["groups"]
assert len(classes)==len(set(classes))==K
assert len(set(g["files"]))==len(label)
assert set(part)=={0,1,2} and set(label)==set(range(K))
assert np.array_equal(np.bincount(part),meta["split"])
def readable(k):
    return classes[k].replace("___"," / ").replace("_"," ")

print("Saved run:",meta)
for p in [out/"groups.npz",out/"results.npz",out/"history.json",out/"meta.json",
          Path("prepare.py"),Path("train.py"),Path("eval_field.py"),
          *[Path(m+".pt") for m in models if Path(m+".pt").is_file()]]:
    with p.open("rb") as handle:
        print(f"{p.name:16} {hashlib.file_digest(handle,'sha256').hexdigest()}")
# %% markdown
r"""
## PlantVillage partitioning by leaf and image identity

We resized the color images to 128 × 128 RGB. We kept photos together if they shared a leaf ID or had identical resized pixels, including indirect matches. We shuffled groups within each class and allocated approximately 80% to training, 10% to validation and 10% to testing. Grouping reduces the chance that a model is evaluated on another view of a training leaf.

For 13,194 photographs we used the filename stem as a leaf ID. Different stems may show the same leaf, and one stem can cover different leaves.
"""
# %% code
def verify_partition(values):
    sets = [set(values[part==j]) for j in range(3)]
    assert all(sets[a].isdisjoint(sets[b]) for a,b in [(0,1),(0,2),(1,2)])
    return [len(s) for s in sets]

ng = verify_partition(group)
verify_partition(g["ids"])
unique_pixels = verify_partition(g["hashes"])
fallback = np.char.startswith(g["ids"].astype(str),"unmapped:")
print(f"Fallback records {fallback.sum():,} | distinct fallback stems {len(set(g['ids'][fallback])):,}")
assert fallback.sum()==13194, "Review the stated fallback count against this export"
print("Partition       Photos   Components   Unique inputs   Fallback    Classes")
counts = np.zeros((K,3),int)
for j,name in enumerate(["Fit","Validation","Test"]):
    use = part==j
    counts[:,j] = np.bincount(label[use],minlength=K)
    assert (counts[:,j]>0).all()
    print(f"{name:13} {use.sum():7,} {ng[j]:12,} {unique_pixels[j]:15,} {fallback[use].sum():10,} {sum(counts[:,j]>0):9}")
mixed = len(set(zip(group,label)))-len(set(group))
print("Excess group/class pairs beyond one per component:",mixed)
print("Largest component:",max(Counter(group).values()),"images")
assert counts.sum()==len(label)
# %% markdown
r"""
### Class frequencies and training weights

We treated healthy potato and healthy tomato as separate classes. We gave each image equal weight in the loss, so common classes contributed more to training. The panels use different scales.
"""
# %% code
fig = Figure(figsize=(11,10),layout="constrained")
axes = fig.subplots(1,3,sharey=True,gridspec_kw={"width_ratios":[1.35,1,1]})
for j,(ax,name,col) in enumerate(zip(axes,["Fit","Validation","Test"],[ink,colors[0],colors[1]])):
    ax.barh(range(K),counts[:,j],color=col,height=.7)
    ax.set_title(f"{name}   ·   {counts[:,j].sum():,}",loc="left",weight="bold",color=ink)
    ax.grid(axis="x",alpha=.2)
    ax.set_xlabel("Images")
    ax.set_xlim(0,counts[:,j].max()*1.26)
    for k,v in enumerate(counts[:,j]):
        ax.text(v+counts[:,j].max()*.018,k,str(v),va="center",fontsize=7)
axes[0].set(yticks=range(K),yticklabels=[f"{k:02}  {readable(k)}" for k in range(K)],ylim=(K-.4,-.6))
axes[0].tick_params(labelsize=7.4)
draw(fig)
large,small = counts[:,0].argmax(),counts[:,0].argmin()
print(f"Fit imbalance: {readable(large)} has {counts[large,0]/counts[small,0]:.1f} times as many photos as {readable(small)}.")
# %% markdown
r"""
## Network architectures and training

| | Scratch CNN | ResNet18 |
|---|---|---|
| Initial weights | Random | ImageNet |
| Layers | Four pairs of 3 × 3 convolutions with batch normalization and ReLU | Four residual stages |
| Classifier | Global average pooling, 20% dropout, 192 → 38 | New 512 → 38 layer |
| Initial learning rate | 0.002 | 0.0003 |

We trained all layers for eight epochs with AdamW, mixed precision, batches of up to 256 and a cosine learning rate schedule. We used random flips and RGB gains from 0.85 to 1.15 during training only. Both networks use ImageNet normalization.

For logits $z$ and label $y$, the loss is $\log\sum_{j=1}^{38}\exp z_j-z_y$. We kept the first epoch with the highest mean validation recall across classes. With one run per network, we cannot separate the effects of pretraining, architecture and learning rate.
"""
# %% code
traces, best = {}, {}
for m in models:
    h = sorted([r for r in history if r["model"]==m],key=lambda r:r["epoch"])
    assert [r["epoch"] for r in h]==list(range(1,9))
    traces[m] = {key:np.array([r[key] for r in h],float) for key in
                 ["epoch","loss","val_loss","accuracy","val_accuracy","val_macro_recall","lr","seconds"]}
    assert all(np.isfinite(a).all() for a in traces[m].values())
    best[m] = int(np.argmax(traces[m]["val_macro_recall"]))
    print(f"{m}     epoch   train CE    val CE    train acc    val acc   macro R     LR      seconds")
    for i,r in enumerate(h):
        print(f"{'*' if i==best[m] else ' ':12} {i+1:3}  {r['loss']:9.4f} {r['val_loss']:9.4f}"
              f" {r['accuracy']:11.2%} {r['val_accuracy']:10.2%} {r['val_macro_recall']:9.2%}"
              f" {r['lr']:9.2g} {r['seconds']:8.1f}")
# %% markdown
r"""
### Learning curves and checkpoint selection

Dotted lines show training, solid lines show validation, and circles mark the selected epochs. We measured training performance on augmented images as the weights changed. We evaluated validation images with the weights fixed at the end of each epoch. A higher validation score therefore need not indicate an easier validation set.
"""
# %% code
fig = Figure(figsize=(11,3.6),layout="constrained")
axes = fig.subplots(1,3)
for m,col in zip(models,colors):
    h = traces[m]
    for ax,metric,train_metric,title in zip(axes,["val_loss","val_accuracy","val_macro_recall"],
            ["loss","accuracy",None],["Cross-entropy","Accuracy","Macro recall"]):
        ax.plot(h["epoch"],h[metric],color=col,label=m,lw=2)
        if train_metric:
            ax.plot(h["epoch"],h[train_metric],color=col,ls=":",lw=1.6)
        ax.scatter(best[m]+1,h[metric][best[m]],s=60,facecolors="white",edgecolors=col,zorder=4)
        ax.set_title(title,loc="left",weight="bold",color=ink)
        ax.set(xticks=range(1,9),xlabel="Epoch")
        if metric!="val_loss":
            ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.grid(alpha=.14)
axes[0].legend(frameon=False,fontsize=8)
draw(fig)
for m in models:
    h = traces[m]["val_macro_recall"]
    print(f"{m} selected epoch {best[m]+1}, macro recall {h.max():.2%}, final minus best {100*(h[-1]-h.max()):+.2f} points.")
lead = traces["ResNet18"]["val_macro_recall"].max()-traces["Scratch"]["val_macro_recall"].max()
display(Markdown(f"At their selected epochs, the difference in validation macro recall is **{100*lead:+.2f} points** "
                 "(ResNet18 minus Scratch). The comparison below uses the saved test logits. "
                 "No external score enters the checkpoint rule."))
# %% markdown
r"""
## Evaluation collections and label assumptions

* **PlantVillage** supplies the held-out groups.
* **PlantDoc** combines both published splits. We mapped crop-only annotations to healthy, although a missing condition does not establish that a leaf is healthy. We therefore also evaluated a smaller set with clearer labels. We included this subset in the full PlantDoc analysis as well, so the two reports are not independent.
* **Mbeya:** We evaluated potato field photographs from Tanzania. We had inspected 32 of these in the [potato study](../study.ipynb) but used none to train or select either CNN. Here we included late blight as well as early blight and healthy leaves, so even the crop-restricted evaluation covers a different set of conditions.

We checked the resized images for exact duplicates and screened original files for conflicting labels. Similar photos and repeated plants can still remain. Both models choose among all 38 labels unless we explicitly supply the crop.
"""
# %% code
y = data["truth"].astype(int)
src = data["source"].astype(str)
keys = data["key"].astype(str)
strict = data["strict"].astype(bool)
pixels, idx = data["images"], data["sample_idx"].astype(int)
N = len(y)
pv = src=="PlantVillage"
doc = src=="PlantDoc"
assert set(src)<={"PlantVillage","PlantDoc","Mbeya"} and pv.any() and doc.any()
assert y.shape==src.shape==keys.shape==strict.shape==(N,)
assert ((y>=0)&(y<K)).all() and strict[~doc].all()
assert len(set(keys))==N
assert set(keys[pv])==set(g["files"][part==2])
lookup = {name:i for i,name in enumerate(g["files"])}
test_index = np.array([lookup[k] for k in keys[pv]])
assert np.array_equal(y[pv],label[test_index])
assert set(keys[~pv]).isdisjoint(g["hashes"])
assert pixels.shape==(len(idx),128,128,3) and pixels.dtype==np.uint8
assert len(set(idx))==len(idx) and idx.min()>=0 and idx.max()<N
image = dict(zip(idx,pixels))
for i,a in image.items():
    expected = g["hashes"][lookup[keys[i]]] if pv[i] else keys[i]
    assert digest(a)==expected
sets = {"PlantVillage":pv,"PlantDoc":doc,"PlantDoc clear":doc & strict}
if (src=="Mbeya").any():
    sets["Mbeya"] = src=="Mbeya"
assert all(mask.any() for mask in sets.values())
print("Evaluation pool      Rows    Labels   Thumbnails")
for s,mask in sets.items():
    print(f"{s:19} {mask.sum():6,} {len(set(y[mask])):8} {mask[idx].sum():11}")
if (out/"dropped.json").exists():
    print("Excluded by evaluator:",json.loads((out/"dropped.json").read_text()))
# %% markdown
r"""
### Mapping PlantDoc folders to crop and condition labels

We marked a mapping as “clear” when the folder name corresponded more directly to a model label. We did not independently verify diagnoses. In particular, a crop name alone does not establish that a leaf is healthy.
"""
# %% code
tree = ast.parse(Path("eval_field.py").read_text(encoding="utf-8"))
mapping = {node.targets[0].id:ast.literal_eval(node.value) for node in tree.body
           if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name)
           and node.targets[0].id in ("docmap","clear")}
assert set(y[doc])<=set(mapping["docmap"].values())
assert np.array_equal(strict[doc],np.isin(y[doc],list(mapping["clear"])))
for raw,k in sorted(mapping["docmap"].items(),key=lambda p:p[1]):
    print(f"{raw:35} {k:02}  {readable(k):49} {'clear' if k in mapping['clear'] else 'broad only'}")
# %% markdown
r"""
## Image composition across collections

We saved up to eight inputs per class and source in file order. Each panel shows the first available example for each label. We identify classes by number. File order determines which examples appear, so these panels do not estimate the frequency of each type of scene.
"""
# %% code
def short(k,width=24):
    return textwrap.fill(f"{k:02}  {readable(k)}",width,break_long_words=True)

def sheet(title,picks,columns=5):
    rows = (len(picks)+columns-1)//columns
    fig = Figure(figsize=(2.2*columns,2.7*rows+.55),layout="constrained")
    axes = fig.subplots(rows,columns,squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax,i in zip(axes.flat,picks):
        ax.imshow(image[i],interpolation="nearest")
        ax.set_title(short(y[i]),fontsize=8.4,color=ink)
    fig.suptitle(title,weight="bold",color=ink)
    draw(fig,99)

for s in dict.fromkeys(src):
    available = idx[src[idx]==s]
    assert set(y[available])==set(y[src==s])
    picks = [available[y[available]==k][0] for k in np.unique(y[available])]
    for start in range(0,len(picks),20):
        chosen = picks[start:start+20]
        sheet(f"{s}   ·   reference labels   /   {start+1}–{start+len(chosen)} of {len(picks)}",
              chosen,min(5,len(chosen)))
# %% markdown
r"""
### Visual variation within a label

We aligned different leaves with the same reference label in each column. Differences in leaf scale and background remain visible even when we hold the crop and condition constant.
"""
# %% code
sources = list(dict.fromkeys(src))
available = {(s,k):idx[(src[idx]==s)&(y[idx]==k)] for s in sources for k in range(K)}
overlap = {k:sum(bool(len(available[s,k])) for s in sources) for k in range(K)}
shared = sorted([k for k in overlap if overlap[k]>=2],key=lambda k:(-overlap[k],k))[:5]
assert shared
fig = Figure(figsize=(2.25*len(shared)+.8,2.45*len(sources)),layout="constrained")
axes = fig.subplots(len(sources),len(shared),squeeze=False)
for r,s in enumerate(sources):
    for c,k in enumerate(shared):
        ax = axes[r,c]
        choices = available[s,k]
        if len(choices):
            ax.imshow(image[choices[0]])
        else:
            ax.text(.5,.5,"No reference",ha="center",va="center",color="#64686d")
        ax.set(xticks=[],yticks=[])
        if r==0:
            ax.set_title(short(k),fontsize=8.5)
        if c==0:
            ax.set_ylabel(s,weight="bold",color=ink)
draw(fig)
# %% markdown
r"""
## Class probabilities and scoring rules

We subtract the largest logit before taking the softmax to avoid overflow.

$$p_j=\frac{\exp(z_j-\max z)}{\sum_{\ell=1}^{38}\exp(z_\ell-\max z)}$$

We define confidence as the largest predicted probability. Top-3 accuracy counts a hit if the reference is among the three highest scores. Negative log likelihood averages $-\log p_y$. The Brier score sums squared errors across all 38 probabilities per photo, then averages over photos. It ranges from 0 to 2.
"""
# %% code
probs, pred, confidence, correct, top3, loss, brier = ({} for _ in range(7))
rows = np.arange(N)
for m in models:
    z = data[m].astype(np.float64)
    assert z.shape==(N,K) and np.isfinite(z).all()
    z -= z.max(axis=1,keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1,keepdims=True))
    p = probs[m] = np.exp(logp)
    pred[m] = z.argmax(1)
    confidence[m] = p.max(1)
    correct[m] = pred[m]==y
    ranked = np.argsort(-z,axis=1,kind="stable")
    top3[m] = (ranked[:,:3]==y[:,None]).any(1)
    loss[m] = -logp[rows,y]
    brier[m] = 1-2*p[rows,y]+(p*p).sum(1)
    np.testing.assert_allclose(p.sum(1),1,atol=1e-12,rtol=0)
    assert np.all(top3[m]>=correct[m])
    assert np.array_equal(pred[m],p.argmax(1))
    assert np.isfinite(loss[m]).all()
a,b = models
for s in sources:
    i = idx[src[idx]==s][0]
    print(f"{s} · row {i} · reference {readable(y[i])}")
    for m in models:
        order = np.argsort(-probs[m][i],kind="stable")[:3]
        print(f"  {m:10}", "   ".join(f"{k:02} {probs[m][i,k]:.2%}" for k in order))
# %% markdown
r"""
### Precision, recall and F1

For class $i$, let $T$ be correct predictions, $A$ actual examples and $P$ predictions of that class. Recall is $T/A$, precision is $T/P$ and F1 is $2T/(A+P)$. We average each metric over the classes present in the reference set, giving rare and common classes equal weight. Predicting any absent class still counts as an error.
"""
# %% code
def divide(x,d):
    return np.divide(x,d,out=np.full_like(d,np.nan,dtype=float),where=d>0)

def report(mask,m):
    cm = np.bincount(K*y[mask]+pred[m][mask],minlength=K*K).reshape(K,K)
    support,assigned = cm.sum(1),cm.sum(0)
    tp = cm.diagonal()
    precision = divide(tp,assigned)
    recall = divide(tp,support)
    f1 = divide(2*tp,support+assigned)
    assert cm.sum()==mask.sum() and tp.sum()==correct[m][mask].sum()
    return cm,support,precision,recall,f1

stats = {}
print("Pool             Model        N    Top 1   Top 3  Macro R  Macro F1   NLL   Brier   Conf")
for s,mask in sets.items():
    for m in models:
        cm,n,precision,recall,f1 = report(mask,m)
        supported = n>0
        vals = [correct[m][mask].mean(),top3[m][mask].mean(),recall[supported].mean(),
                f1[supported].mean(),loss[m][mask].mean(),brier[m][mask].mean(),confidence[m][mask].mean()]
        stats[s,m] = vals
        print(f"{s:16} {m:9} {mask.sum():6,} {vals[0]:7.2%} {vals[1]:7.2%} {vals[2]:8.2%}"
              f" {vals[3]:8.2%} {vals[4]:6.3f} {vals[5]:7.3f} {vals[6]:7.2%}")
for m in models:
    print(f"{m} · broad PlantDoc minus held-out PlantVillage: "
          f"{100*(stats['PlantDoc',m][0]-stats['PlantVillage',m][0]):+.2f} accuracy points.")
display(Markdown(f"**How much does the crosswalk matter?** The clear subset retains "
                 f"{sets['PlantDoc clear'].sum()/doc.sum():.1%} of PlantDoc. For ResNet18 the change "
                 f"from the broad to the conservative set is "
                 f"{100*(stats['PlantDoc clear',b][0]-stats['PlantDoc',b][0]):+.2f} points. "
                 "Both numbers use exactly the same model and 38 possible answers."))
# %% markdown
r"""
### Crop identification and condition errors

We classified each incorrect prediction as either a wrong crop or a wrong condition on the correct crop. We did not supply the crop to either network. Because the PlantDoc subsets differ in class frequencies as well as label clarity, we cannot attribute a difference in error rates solely to annotation quality.
"""
# %% code
crop = np.array([s.split("___")[0] for s in classes])
assert len(set(crop))<K and len(set(crop))>1
fig = Figure(figsize=(10,4.7),layout="constrained")
ax = fig.subplots()
ticks = []
for s,mask in sets.items():
    for m in models:
        crop_ok = crop[pred[m][mask]]==crop[y[mask]]
        hit = correct[m][mask]
        rates = [hit.mean(),(crop_ok & ~hit).mean(),(~crop_ok).mean()]
        assert np.isclose(sum(rates),1)
        start = 0
        for val,col,name in zip(rates,["#14796b","#e1a74a","#8a4051"],
                                ["Exact","Right crop, wrong condition","Wrong crop"]):
            ax.barh(len(ticks),val,left=start,height=.72,color=col,label=name if not ticks else None)
            if val>.075:
                ax.text(start+val/2,len(ticks),f"{val:.1%}",ha="center",va="center",
                        color=ink if col=="#e1a74a" else "white",fontsize=9)
            start += val
        ticks.append(f"{s}  ·  {m}")
ax.set(yticks=range(len(ticks)),yticklabels=ticks,xlim=(0,1),ylim=(len(ticks)-.5,-.5))
ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
ax.legend(ncol=3,loc="upper center",bbox_to_anchor=(.5,-.08),frameon=False,fontsize=9)
draw(fig)
# %% markdown
r"""
### Scores by class

We report the number of reference photographs as N. When a model never predicts a represented class, precision is undefined (a dash), while recall and F1 are both zero.
"""
# %% code
def pct(v):
    return f"{v:6.1%}" if np.isfinite(v) else "     —"

for s,mask in sets.items():
    print(f"\n{s}   ·   percentages                                    Scratch                 ResNet18")
    print("ID  Class                                       N       P      R     F1        P      R     F1")
    results = [report(mask,m) for m in models]
    n = results[0][1]
    for k in np.flatnonzero(n):
        row = [" ".join(pct(r[j][k]) for j in (2,3,4)) for r in results]
        print(f"{k:02}  {readable(k):41} {n[k]:5}  {row[0]}   {row[1]}")
# %% markdown
r"""
## Patterns of confusion between classes

Rows are reference labels and columns are predictions. Each row sums to one. White squares mark correct answers. We list the most frequent errors by count below each plot. A large fraction of a rare class can represent fewer mistakes than a small fraction of a common one.
"""
# %% code
for s in sources:
    mask = sets[s]
    active = np.unique(y[mask])
    fig = Figure(figsize=(12,max(3.3,len(active)*.17+1.8)),layout="constrained")
    axes = fig.subplots(1,2)
    for ax,m in zip(axes,models):
        cm,n,*_ = report(mask,m)
        rates = cm[active]/n[active,None]
        im = ax.imshow(rates,cmap="viridis",aspect="auto",interpolation="nearest",vmin=0,vmax=1)
        ax.set(xticks=np.arange(0,K,2),yticks=range(len(active)),yticklabels=[f"{k:02}" for k in active],
               xlabel="Predicted class ID",ylabel="Reference ID")
        ax.tick_params(labelsize=7)
        ax.set_title(f"{s}   /   {m}",weight="bold",loc="left",color=ink)
        ax.scatter(active,range(len(active)),marker="s",s=32,facecolors="none",edgecolors="white",lw=.55)
    fig.colorbar(im,ax=axes.tolist(),shrink=.75,label="Share of reference row")
    draw(fig)
    for m in models:
        cm,n,*_ = report(mask,m)
        np.fill_diagonal(cm,0)
        print(f"{s}  ·  {m}   frequent errors")
        for pos in np.argsort(-cm.ravel(),kind="stable")[:5]:
            i,j = divmod(int(pos),K)
            if cm[i,j]:
                print(f"  {cm[i,j]:4}/{n[i]:4}  {readable(i)}  →  {readable(j)}")
# %% markdown
r"""
### Examples of hits and misses

We selected these examples after scoring to illustrate disagreements and confident errors. Their frequency in the gallery does not represent their frequency in the test set. The title gives the row and reference label. S is Scratch and R is ResNet18. Each caption gives the prediction and its probability.
"""
# %% code
def decision_sheet(s):
    pool = idx[src[idx]==s]
    both = correct[a]&correct[b]
    neither = ~correct[a]&~correct[b]
    picked = []
    def take(condition,rank,limit):
        valid = pool[condition[pool]]
        order = valid[np.argsort(-rank[valid],kind="stable")]
        selected = [i for i in order if i not in picked][:limit]
        picked.extend(selected)
    take(both,confidence[a]+confidence[b],1)
    take(~correct[b],confidence[b],1)
    take(~correct[a]&correct[b],confidence[a],1)
    take(neither,confidence[a]+confidence[b],3)
    take(~both,confidence[b],6-len(picked))
    take(np.ones(N,bool),confidence[a],6-len(picked))
    fig = Figure(figsize=(11,9.6),layout="constrained")
    fig.get_layout_engine().set(h_pad=.16,w_pad=.06)
    axes = fig.subplots(2,3)
    for ax in axes.flat:
        ax.axis("off")
    for ax,i in zip(axes.flat,picked):
        ax.axis("on")
        ax.set(xticks=[],yticks=[])
        ax.imshow(image[i])
        ax.set_title(textwrap.fill(f"#{i}  ·  {readable(y[i])}",34),fontsize=9,weight="bold",
                     color=ink if strict[i] else "#83520b")
        labels = []
        for initial,m in zip(("S","R"),models):
            result = "hit" if correct[m][i] else "miss"
            labels.append(textwrap.fill(f"{initial} {result} {confidence[m][i]:.1%}  {readable(pred[m][i])}",40))
        ax.set_xlabel("\n".join(labels),fontsize=8.2,color=ink,labelpad=7)
    fig.suptitle(f"{s}   /   reference above, predictions below",weight="bold",color=ink)
    draw(fig)
    print(f"{s} · row | reference | Scratch | ResNet18")
    for i in picked:
        print(i, readable(y[i]), *(f"{readable(pred[m][i])} ({confidence[m][i]:.3%})" for m in models), sep=" | ")

for s in sources:
    decision_sheet(s)
    candidates = idx[(src[idx]==s)&~correct[b][idx]]
    if candidates.size:
        i = candidates[confidence[b][candidates].argmax()]
        ref_rank = 1+sum(probs[b][i]>probs[b][i,y[i]])
        kind = "a different crop" if crop[y[i]]!=crop[pred[b][i]] else "another condition on the same crop"
        display(Markdown(f"**{s} · thumbnail row {i}.** The most confident ResNet18 error among exported "
                         f"examples assigns {confidence[b][i]:.1%} to **{readable(pred[b][i])}**, {kind}. "
                         f"The archive reference, {readable(y[i])}, ranks {ref_rank} with "
                         f"{probs[b][i,y[i]]:.2%}. Scratch predicts {readable(pred[a][i])} "
                         f"at {confidence[a][i]:.1%}."))
# %% markdown
r"""
Ochre titles mark the less certain PlantDoc mappings. Photos can show several leaves or include text. We counted errors across all images with at least 90% confidence, including those without thumbnails.
"""
# %% code
available_image = np.zeros(N,bool)
available_image[idx] = True
for s,mask in sets.items():
    for m in models:
        high = mask & (confidence[m]>=.90)
        wrong = high & ~correct[m]
        risk = wrong.sum()/high.sum() if high.any() else float("nan")
        print(f"{s:16} {m:9} {wrong.sum():5}/{high.sum():5} high-confidence errors "
              f"({pct(risk)} risk)  ·  {(wrong&available_image).sum()} with thumbnails")
# %% markdown
r"""
## Paired comparison of model accuracy

We counted photographs classified correctly by ResNet-18 alone ($u$) and by the scratch CNN alone ($v$). The accuracy difference is $(u-v)/n$ because photographs on which both models were correct or both were wrong contribute equally to their accuracies. The exact two-sided McNemar test assumes independent pairs and, under the null hypothesis, equal probabilities for the two types of disagreement. We interpret the p-values descriptively because the reports overlap and we did not adjust for multiple tests.

We used Wilson 95% intervals for individual accuracies. For the difference, we resampled PlantVillage groups or external photo IDs, keeping both predictions together and weighting each photo equally.
"""
# %% code
def wilson(hits,n):
    z = 1.95996398454
    p = hits/n
    denom = 1+z*z/n
    mid = (p+z*z/(2*n))/denom
    radius = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/denom
    return max(0,mid-radius),min(1,mid+radius)

def paired_interval(delta,unit,seed=431,reps=3000):
    _,codes = np.unique(unit,return_inverse=True)
    sizes = np.bincount(codes)
    values = np.bincount(codes,weights=delta)
    assert sizes.sum()==len(delta) and np.isclose(values.sum(),delta.sum())
    rng = np.random.default_rng(seed)
    samples = np.empty(reps)
    chunk = max(1,min(64,500000//len(sizes)))
    for start in range(0,reps,chunk):
        take = rng.integers(len(sizes),size=(min(chunk,reps-start),len(sizes)))
        samples[start:start+len(take)] = values[take].sum(1)/sizes[take].sum(1)
    return len(sizes),np.quantile(samples,[.025,.975])

intervals = {}
for s,mask in sets.items():
    n = mask.sum()
    u = sum(correct[b][mask] & ~correct[a][mask])
    v = sum(correct[a][mask] & ~correct[b][mask])
    both = (correct[a][mask] & correct[b][mask]).sum()
    neither = n-u-v-both
    diff = correct[b][mask].astype(int)-correct[a][mask].astype(int)
    assert diff.sum()==u-v and neither>=0
    pval = binomtest(int(u),int(u+v),.5).pvalue if u+v else 1.
    ptext = f"{pval:.3g}" if pval>0 else "below floating-point resolution"
    units = group[test_index] if s=="PlantVillage" else keys[mask]
    number,(lo,hi) = paired_interval(diff,units)
    intervals[s] = (diff.mean(),lo,hi)
    print(f"\n{s} · both right {both:,} | S only {v:,} | R only {u:,} | neither {neither:,}")
    for m in models:
        hits = correct[m][mask].sum()
        low,high = wilson(hits,n)
        print(f"  {m:10} {hits/n:.2%}   Wilson [{low:.2%}, {high:.2%}]")
    print(f"  R minus S {100*diff.mean():+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}]"
          f"   {number:,} units   exact paired p {ptext}")
# %% markdown
r"""
We plot the middle 95% of 3,000 bootstrap estimates as interval bars. Repeated plants or websites could make them too narrow. They leave out variation across training runs, splits, sites and label choices.
"""
# %% code
fig = Figure(figsize=(8.8,3.5),layout="constrained")
ax = fig.subplots()
for j,(s,(estimate,lo,hi)) in enumerate(intervals.items()):
    ax.plot([100*lo,100*hi],[j,j],color=ink,lw=2)
    ax.scatter(100*estimate,j,s=56,color=colors[1],zorder=3)
    ax.annotate(f"{estimate*100:+.2f}",(estimate*100,j),xytext=(0,10),
                textcoords="offset points",ha="center",fontsize=9)
ax.axvline(0,ls="--",color="#84898e")
ax.set(yticks=range(len(sets)),yticklabels=list(sets),ylim=(len(sets)-.5,-.65),
       xlabel="ResNet18 minus Scratch  ·  percentage points")
ax.grid(axis="x",alpha=.2)
ax.margins(x=.15)
draw(fig)
# %% markdown
r"""
### Test performance by leaf identifier availability

We compared test photos with and without a matching leaf ID. Class mix and acquisition batches can differ, so we cannot establish from this comparison whether related images crossed the split.
"""
# %% code
for use,name in [(fallback[test_index],"Fallback"),(~fallback[test_index],"Map matched")]:
    subset = np.flatnonzero(pv)[use]
    if len(subset):
        print(f"{name:13} {len(subset):5,} images  {len(set(y[subset])):2} classes",
              *[f"  {m}: {correct[m][subset].mean():.2%}" for m in models])
# %% markdown
r"""
## Calibration and error rates among retained predictions

We grouped predictions into bins ten percentage points wide. Below the diagonal, the model is overconfident. Larger dots represent more photos. Expected calibration error averages the absolute gaps between accuracy and confidence, weighted by bin size. The signed average can hide opposing errors.

Coverage is the share kept above a cutoff. Risk is the fraction wrong among those kept. We kept tied scores together. Risk is undefined if none remain.
"""
# %% code
def reliability(c,hit):
    bin_id = np.searchsorted(np.arange(1,10)/10,c,side="right")
    table = []
    for j in np.unique(bin_id):
        here = bin_id==j
        table.append((here.sum(),c[here].mean(),hit[here].mean()))
    count,x,z = np.array(table).T
    assert count.sum()==len(c)
    return count,x,z,np.average(abs(x-z),weights=count)

def retained_curve(c,hit):
    order = np.argsort(-c,kind="stable")
    end = np.r_[np.flatnonzero(np.diff(c[order])!=0),len(c)-1]
    size = end+1
    risk = np.cumsum(~hit[order])[end]/size
    assert np.isclose(risk[-1],1-hit.mean())
    return size/len(c),risk

fig = Figure(figsize=(10,3.15*len(sets)),layout="constrained")
axes = fig.subplots(len(sets),2)
for (s,mask),(ax,bx) in zip(sets.items(),axes):
    ax.plot([0,1],[0,1],"--",lw=1,color="#7a8990")
    for m,col,symbol in zip(models,colors,["o","^"]):
        c,hit = confidence[m][mask],correct[m][mask]
        count,x,z,ece = reliability(c,hit)
        ax.scatter(x,z,s=16+190*count/len(c),alpha=.85,color=col,marker=symbol,label=m)
        cov,risk = retained_curve(c,hit)
        bx.plot(cov,risk,color=col,lw=1.6,label=m)
        print(f"{s:16} {m:10} gap {c.mean()-hit.mean():+7.2%}   ECE {ece:6.2%}   NLL {loss[m][mask].mean():.3f}")
    for axis,xlab,ylab in [(ax,"Mean confidence","Fraction correct"),(bx,"Coverage","Retained risk")]:
        axis.set(xlim=(-.025,1.025),ylim=(-.035,1.045),xlabel=xlab,ylabel=ylab)
        axis.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        axis.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        axis.grid(alpha=.15)
    ax.set_title(s+"  /  reliability",loc="left",weight="bold",fontsize=11)
    bx.set_title(s+"  /  withholding uncertain cases",loc="left",weight="bold",fontsize=11)
axes[0,0].legend(frameon=False,fontsize=8)
draw(fig)
gap_pv = stats["PlantVillage",b][-1]-stats["PlantVillage",b][0]
gap_doc = stats["PlantDoc",b][-1]-stats["PlantDoc",b][0]
display(Markdown(f"ResNet18’s mean confidence minus accuracy changes from **{100*gap_pv:+.2f} points** "
                 f"on PlantVillage to **{100*gap_doc:+.2f} points** on PlantDoc. "
                 "The reliability curve shows where the aggregate gap comes from. "
                 "The cutoff table below tests how much of it survives withholding uncertain images."))
# %% markdown
r"""
### Confidence cutoffs

We used the same cutoffs on each collection. We counted errors among retained predictions alongside the photographs excluded at each cutoff. We did not calibrate the probabilities or choose a cutoff for use on farms.
"""
# %% code
print("Source           Model          t   Retained   Coverage   Errors    Risk")
for s,mask in sets.items():
    for m in models:
        for t in [.5,.8,.9,.95,.99]:
            keep = mask & (confidence[m]>=t)
            errors = (~correct[m] & keep).sum()
            risk = errors/keep.sum() if keep.any() else np.nan
            print(f"{s:16} {m:10} {t:4.0%} {keep.sum():9,} {keep.sum()/mask.sum():10.1%} {errors:7,}   {pct(risk)}")
# %% markdown
r"""
## Separating class frequency changes from changes in recall

We estimated the accuracy we would expect if each class retained its PlantVillage recall but occurred as often as in the external collection. All 38 predictions remain possible. Let $p_k,q_k$ be the original and external class frequencies and $r_k,s_k$ their recalls.

$$A_\mathrm{external}-A_\mathrm{PV}=\underbrace{\sum_k(q_k-p_k)r_k}_{\text{class mix}}+\underbrace{\sum_{k:q_k>0}q_k(s_k-r_k)}_{\text{within-label change}}.$$

Every external label occurs in PlantVillage. The first term estimates how accuracy would change if only the class frequencies changed. The second measures the remaining difference at the external frequencies. It includes the effects of differences in image content and possible labelling errors.
"""
# %% code
decomposition = {}
print("External pool     Model       PV raw   PV remixed   External    Mix pp   Within pp")
for s,mask in sets.items():
    if s=="PlantVillage":
        continue
    for m in models:
        _,base_n,_,r,_ = report(pv,m)
        _,ext_n,_,t,_ = report(mask,m)
        present = ext_n>0
        assert (base_n[present]>0).all()
        q = ext_n/ext_n.sum()
        old = stats["PlantVillage",m][0]
        remixed = q@r
        actual = stats[s,m][0]
        within = q[present]@(t[present]-r[present])
        assert np.isclose(remixed+within,actual)
        decomposition[s,m] = remixed-old,within
        print(f"{s:16} {m:10} {old:7.2%}  {remixed:10.2%} {actual:10.2%} {100*(remixed-old):9.2f} {100*within:11.2f}")
# %% markdown
r"""
### Recall differences for shared labels

Reweighting ResNet-18’s PlantVillage results to match Mbeya increased expected accuracy from 99.13% to 99.67%. We observed only 0.04%. The decline therefore arose within the shared labels, despite a slightly more favourable class mix.

We plotted external recall minus PlantVillage recall for each shared label. Counts in parentheses give external sample sizes. A few errors can substantially change recall for small classes.
"""
# %% code
for s in sources:
    if s=="PlantVillage":
        continue
    diff_by_label = {}
    for m in models:
        _,n,_,rec,_ = report(sets[s],m)
        base_rec = report(pv,m)[3]
        diff_by_label[m] = 100*(rec-base_rec)
    ids = np.flatnonzero(n)
    ids = ids[np.argsort(diff_by_label[b][ids])]
    fig = Figure(figsize=(10.3,max(3.3,.28*len(ids)+1.4)),layout="constrained")
    ax = fig.subplots()
    ax.axvline(0,color="#6e7378",ls="--",lw=1)
    for m,col,marker,offset in zip(models,colors,["o","^"],[-.12,.12]):
        ax.scatter(diff_by_label[m][ids],np.arange(len(ids))+offset,label=m,color=col,marker=marker,s=28)
    ax.set(yticks=range(len(ids)),yticklabels=[f"{readable(k)}   ({n[k]:,})" for k in ids],
           ylim=(len(ids)-.5,-.5),xlabel=f"{s} minus PlantVillage recall  ·  percentage points")
    ax.tick_params(axis="y",labelsize=8)
    ax.grid(axis="x",alpha=.16)
    ax.legend(ncol=2,frameon=False,loc="lower center",bbox_to_anchor=(.5,1))
    draw(fig)
# %% markdown
r"""
## Mbeya classification with the crop supplied

After examining the errors, we restricted each network’s predictions to healthy potato, early blight and late blight. We reused the same scores without refitting either network. Always predicting the most frequent condition would yield 50.85% accuracy. This retrospective comparison measures condition recognition given the crop and does not replace the 38-class evaluation.
"""
# %% code
if (src=="Mbeya").any():
    subset=src=="Mbeya"
    potato=np.flatnonzero(np.char.startswith(np.asarray(classes,dtype=str),"Potato___"))
    assert potato.tolist()==[20,21,22]
    target=y[subset]-20
    print("Majority baseline:",np.bincount(target).max()/len(target))
    fig=Figure(figsize=(12,4.6),layout="constrained")
    names=["Early blight","Late blight","Healthy"]
    for axis,model in zip(fig.subplots(1,2),["Scratch","ResNet18"]):
        raw=data[model][subset]
        known=raw[:,potato].argmax(1)
        counts=np.bincount(3*target+known,minlength=9).reshape(3,3)
        rates=counts/counts.sum(axis=1,keepdims=True)
        print(model,"unrestricted potato calls",np.isin(raw.argmax(1),potato).sum(),
              "known crop accuracy",round((known==target).mean(),5),"macro recall",round(np.diag(rates).mean(),5))
        axis.imshow(rates,cmap="Blues",vmin=0,vmax=1)
        axis.set(xticks=range(3),xticklabels=names,yticks=range(3),yticklabels=names,
                 title=model+" · potato labels only",xlabel="Prediction",ylabel="Field label")
        for i,j in np.ndindex(3,3):
            axis.text(j,i,f"{counts[i,j]:,}\n{rates[i,j]:.1%}",ha="center",va="center",color="white" if rates[i,j]>.55 else "#132942")
    draw(fig)
# %% markdown
r"""
## Crop identification as a source of field error

We measured 99.13% accuracy for ResNet-18 on the PlantVillage test set. On the 37,905 Mbeya photographs, it identified potato only 14 times and classified all 14 correctly (0.04% overall). When we restricted the choice to potato conditions, accuracy across all 37,905 photographs rose to 79.47%. The network often ranked the annotated potato condition above the other potato conditions while assigning an even higher score to another crop. With the same restriction, the CNN trained from scratch achieved 43.85%, below the 50.85% majority baseline.
"""
# %% code
for s,mask in sets.items():
    gain,lo,hi = intervals[s]
    print(f"{s} (n={mask.sum():,}) · Scratch {stats[s,a][0]:.2%}, ResNet18 {stats[s,b][0]:.2%}, "
          f"difference {100*gain:+.2f} pp [{100*lo:+.2f}, {100*hi:+.2f}]")
    if s!="PlantVillage":
        mix,within = decomposition[s,b]
        print(f"  ResNet18 change from PlantVillage: class mix {100*mix:+.2f} pp, within-label change {100*within:+.2f} pp.")
    wrong = mask & ~correct[b]
    if wrong.any():
        other = (crop[pred[b][wrong]]!=crop[y[wrong]]).mean()
        print(f"  Wrong crop in {other:.1%} of ResNet18 mistakes. "
              f"{sum(confidence[b][wrong]>=.9):,} errors had at least 90% confidence.")
print(f"Verified {N:,} distinct evaluation keys, {len(idx):,} linked thumbnails and {K} outputs per model.")
pv_gap = stats["PlantVillage",b][0]-stats["PlantVillage",a][0]
doc_gap = stats["PlantDoc",b][0]-stats["PlantDoc",a][0]
mix,within = decomposition["PlantDoc",b]
driver = "changes within shared labels" if abs(within)>abs(mix) else "a different class mix"
display(Markdown(f"**What changed outside the controlled collection?** The paired gap between recipes "
                 f"moves from {100*pv_gap:+.2f} points in PlantVillage to {100*doc_gap:+.2f} points on broad PlantDoc. "
                 f"For ResNet18, the larger absolute contribution to the difference between sources comes from "
                 f"**{driver}**. The reweighting calculation cannot distinguish label noise from changes in the images."))
# %% markdown
r"""
Both networks must select a known label even when none applies. To evaluate this limitation, we would include conditions outside the 38 classes in a study on new farms, record plant identifiers and verify labels independently.

## Data and credits

* **PlantVillage** — Mohanty, Hughes and Salathé. [Image credits](../CREDITS.md).
* **PlantDoc** — Singh and colleagues, PlantDoc-Dataset, revision 5467f6012d78d1c446145d5f582da6096f852ae8.
* **Mbeya** — Hudson Laizer, Neema Mduma, Dina Machuve, Tumaini Lyimo, Claire Babirye, Jenifa Swai and Adam Siwingwa, Irish Potato Imagery Dataset for Early Detection of Crop Diseases, DOI 10.5281/zenodo.8286529.

The galleries show resized RGB inputs with labels outside the frame. We scored every included photo. See [methods and data links](../METHODS.md) for the files and commands.

## [Preparing the images](prepare.py)

{{prepare.py}}

## [Training](train.py)

{{train.py}}

## [Evaluation](eval_field.py)

We evaluated field images using the model definitions and fitted weights from training.

{{eval_field.py}}

## Conflicting labels

After scoring, we compared SHA-256 hashes for files with matching sizes and CRC values. We removed 9 PlantDoc and 86 Mbeya entries with conflicting labels. The counts in dropped.json come before this check. Re-encoded copies can escape it.

{{duplicates.py}}

{{resolve.py}}
"""
