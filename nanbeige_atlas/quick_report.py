"""Summarize a saved uncalibrated diagnostic without loading the model."""
import json
import sys
import numpy as np

def report(filename):
    with np.load(filename) as z:
        ids=z['sel']
        a,b,y=(z[k][ids] for k in ('a','b','y'))
        raw=z['ll']
        assert np.isfinite(raw).all() and raw.shape==(len(ids),2)
        assert np.array_equal(ids,np.flatnonzero(z['gap']<1.75))
        assert np.all(a!=b)
        flip=raw[:,1]>raw[:,0]
        fixed=int((flip&(b==y)).sum())
        lost=int((flip&(a==y)).sum())
        correct=int((a==y).sum())
        return dict(candidates=len(ids),truth_in_pair=int(((a==y)|(b==y)).sum()),
                    baseline_correct=correct,raw_correct=correct+fixed-lost,
                    flips=int(flip.sum()),fixed=fixed,lost=lost,
                    ties=int((raw[:,0]==raw[:,1]).sum()))

if __name__=='__main__':
    print(json.dumps(report(sys.argv[1])))
