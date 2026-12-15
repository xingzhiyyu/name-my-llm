"""Replacement votes shared by the live preview and the full ensemble."""
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize

from ours_runners import center_self_included, log_softmax_np
from prompt_groups import capped_agglo


def we_groups(emb, log):
    assert emb.ndim==2 and len(emb)>0 and np.isfinite(emb).all()
    assert np.allclose(np.linalg.norm(emb,axis=1),1,atol=2e-4)
    # A ceiling of 18 is a size cap, not an assertion that groups of 18 exist.
    # Raise the original 0.70 floor for a high background cosine distribution.
    sampled = emb[np.random.default_rng(42).permutation(len(emb))[:1024]]
    pairs = (sampled @ sampled.T)[np.triu_indices(len(sampled),1)]
    floor = max(.70,float(np.quantile(pairs,.98))) if len(sampled)>=100 else .70
    groups = capped_agglo(emb @ emb.T,18,floor)
    counts = np.bincount(groups)
    assert counts.max()<=18
    log('WEMM_GROUPS_OK',len(emb), 'threshold',round(floor,5),
        'grouped',int((counts[groups]>1).sum()),'largest',int(counts.max()))
    return groups


def read_wemm(path, test_ids, labels, ntrain, log):
    with np.load(path,allow_pickle=False) as z:
        assert z['ids'].tolist()==list(test_ids)
        names=z['labels'].tolist()
        assert sorted(names)==sorted(labels) and len(names)==18
        logits=z['logits'][:,[names.index(c) for c in labels]].astype(np.float64)
        assert logits.shape==(len(test_ids),18) and np.isfinite(logits).all()
        assert z['query'].shape==(len(test_ids),4096) and z['reference'].shape==(ntrain,4096)
        return we_groups(z['query'],log), we_groups(z['reference'],log), logits


def mix_wemm(P, logits, graph, weight, log):
    # One prediction per row, in the post-GSQ slot formerly used for Native Q8.
    assert 0 < weight < 1 and P.shape==logits.shape and np.isfinite(P).all()
    centered = center_self_included(logits,graph)
    lp = log_softmax_np(.5*logits+.5*centered)
    agreement = float((P.argmax(1)==lp.argmax(1)).mean())
    if len(P)>=100 and agreement<.35:
        raise ValueError(f'Unexpected WeMM label agreement {agreement:.4f}')
    Z = (1-weight)*np.log(np.maximum(P,1e-15)) + weight*lp
    probs = np.exp(log_softmax_np(Z))
    assert np.isfinite(probs).all() and np.allclose(probs.sum(1),1)
    log('WEMM_VOTE_OK',weight,'agreement',round(agreement,4))
    return probs


def run_debmark(spec,texts,labels,graph,log=print):
    from debmark import predict_deberta_logits
    path = Path(spec['ckpt'])
    assert (path/'marks.pt').is_file()
    raw = predict_deberta_logits(texts,path,labels)
    log('DEBMARK_OK',raw.shape)
    return spec['w']*log_softmax_np(center_self_included(raw/spec['temp'],graph))


def run_linear(spec,texts,labels,graph,log=print):
    path=Path(spec['ckpt'])
    vocab=json.loads((path/'vocab.json').read_text())
    with np.load(path/'portable_model.npz',allow_pickle=False) as f:
        classes=f['classes'].astype(str).tolist()
        assert sorted(classes)==sorted(labels)
        X=build_tfidf(texts,vocab['char_vocab'],vocab['word_vocab'],f['char_idf'],f['word_idf'])
        z=(X@f['coef'].T+f['intercept'])[:,[classes.index(c) for c in labels]]
    assert z.shape==(len(texts),18) and np.isfinite(z).all()
    alpha=graph[1]
    t=(1-alpha)*.654+alpha*.393
    log('LINEAR120K_OK',z.shape)
    return spec['w']*log_softmax_np(center_self_included(z,graph)/t[:,None])
