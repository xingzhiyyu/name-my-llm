import json
from pathlib import Path
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parent
info=json.loads((root/'cache'/'final'/'ready.json').read_text())
order=np.random.default_rng(42).permutation(len(info['shards']))
groups=[]
for start in range(0,len(order),8):
    y=np.concatenate([np.load(root/'cache'/'final'/info['shards'][i]['y']) for i in order[start:start+8]])
    counts=np.bincount(y,minlength=18)
    groups.append({'classes':int(sum(counts>0)),'largest_fraction':float(counts.max()/len(y))})
print('Training shard-group class mix:',groups)
p=root/'results'/'augmented_plain'/'predictions.csv'
if p.exists():
    frame=pd.read_csv(p);print('Full plain prediction counts:',frame.predicted_model.value_counts().to_dict())
    print('True counts:',frame.model.value_counts().to_dict())
