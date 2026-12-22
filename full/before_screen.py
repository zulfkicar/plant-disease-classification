# Keep original predicted logits and matching keys for the ambiguity sensitivity calculation.
import numpy as np
np.savez_compressed("prescreen.npz",truth=[r[2] for r in meta_rows],key=[r[1] for r in meta_rows],source=[r[0] for r in meta_rows],**{k:np.concatenate(v) for k,v in pred.items()})
print(len(meta_rows))

