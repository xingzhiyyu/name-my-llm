"""Run from the project root with python -m qwen8b_depth.eval_fusion."""
import json
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.preprocessing import StandardScaler

from artifacts.modernbert_large.eval_pb115_6mod import (
    ART, ROOT, RUN_DIR, CLASSES_N, POE_SCALE, W5, T_DEB, T_GEMMA, T_LLAMA,
    T_LIN_RAW, T_LIN_CENTERED, apply_pb115, load_pb115_functions,
    center_self_included, compute_adaptive_alpha, build_sparse_sim_graph,
    paired_boot_ci, sinkhorn,
)

OUT = ART / "qwen8b_depth/fusion"
PB115_DIR = OUT / "inputs"


def load_aligned(path, ids, classes):
    with np.load(path, allow_pickle=True) as f:
        r = pd.Index(f["ids"]).get_indexer(ids)
        c = pd.Index(f["classes"]).get_indexer(classes)
        assert min(r) >= 0 and min(c) >= 0
        z = f["logits"][np.ix_(r,c)].astype(float)
        assert np.isfinite(z).all()
        return z


def main():
    train = pd.read_csv(ART / "mlp/train_split.csv", dtype=str).set_index("id")
    valid = pd.read_csv(ART / "mlp/validation_split.csv", dtype=str).set_index("id")
    assert not (set(train.prompt_id) & set(valid.prompt_id))
    ids = valid.index.to_numpy()
    groups = valid.prompt_id.to_numpy()

    folds = pd.read_csv(ART / "qlora_data/folds.csv", dtype={"id": str}).set_index("id")
    clean = folds.loc[valid.index].fold.to_numpy() != 0

    # TF-IDF & Linear
    kernel = runpy.run_path(str(ROOT / "kaggle_submission/deberta120k_linear_blend_kernel/infer.py"))
    lin_dir = ROOT / "kaggle_submission/pool120k_dataset"
    vocab = json.loads((lin_dir / "vocab.json").read_text())
    with np.load(lin_dir / "portable_model.npz") as w:
        classes = w["classes"].tolist()
        x_tfidf = kernel["build_tfidf"](
            valid.text.tolist(), vocab["char_vocab"], vocab["word_vocab"], w["char_idf"], w["word_idf"]
        )
        z_lin_raw = (x_tfidf @ w["coef"].T + w["intercept"]).astype(np.float64)

    y = pd.Index(classes).get_indexer(valid.model)
    W = build_sparse_sim_graph(x_tfidf)
    alpha, w_sum, n_eff = compute_adaptive_alpha(W)

    # DeBERTa
    deb_run = ART / "deberta_gpuhome/pool120k_results/extra_epoch"
    deb_ids = pd.Index(pd.read_csv(deb_run / "best_acc_predictions.csv", dtype=str).id)
    deb_cfg = json.loads((ROOT / "kaggle_submission/deberta_pool120k_dataset/config.json").read_text())
    deb_classes = [deb_cfg["id2label"][str(i)] for i in range(CLASSES_N)]
    assert set(ids) <= set(deb_ids) and set(classes) == set(deb_classes)
    z_deb = np.load(deb_run / "best_acc_logits.npy")[
        np.ix_(deb_ids.get_indexer(ids), pd.Index(deb_classes).get_indexer(classes))
    ].astype(np.float64)

    # Qwen / Llama / Gemma / ModernBERT
    ql = np.load(ART / "four_model_eval/output/val_logits_qwen9250_llama6500.npz", allow_pickle=True)
    ql_r, ql_c = pd.Index(ql["ids"]).get_indexer(ids), pd.Index(ql["classes"]).get_indexer(classes)
    assert min(ql_r) >= 0 and min(ql_c) >= 0
    z_llama = ql["llama6500"][np.ix_(ql_r, ql_c)].astype(np.float64)
    z_qwen_rocm = load_aligned(ART / "qwen9250_rocm/runs/20261212-131714/epoch_3/val_logits.npz", ids, classes)
    z_gemma = load_aligned(ART / "gemma4_12b_qlora/logits/gemma4_12b_bf16_s8000_train_logits.npz", ids, classes)

    z_mb_e6 = load_aligned(RUN_DIR / "stage2/evals/epoch_6/val_logits.npz", ids, classes)

    # Pre-center components
    t_lin = (1.0 - alpha) * T_LIN_RAW + alpha * T_LIN_CENTERED
    zl = center_self_included(z_lin_raw, W, alpha, w_sum, n_eff) / t_lin[:, None]
    zd = center_self_included(z_deb / T_DEB, W, alpha, w_sum, n_eff)
    zq_r = center_self_included(z_qwen_rocm / 1.16, W, alpha, w_sum, n_eff)
    zm = center_self_included(z_llama / T_LLAMA, W, alpha, w_sum, n_eff)

    zmb_e6 = center_self_included(z_mb_e6 / 3.67, W, alpha, w_sum, n_eff)

    # Fit PB115 head ONLY on official 2,159 train split (strictly zero leakage)
    spec = json.loads((PB115_DIR / "spec.json").read_text())
    frame = pd.concat(
        [
            pd.read_csv(PB115_DIR / f"{tag}_features.csv", dtype={"id": str})
            .set_index("id")
            .add_prefix(f"{tag}:")
            for tag in ("flash", "glm53")
        ],
        axis=1,
    )
    for key in spec["diff_features"]:
        frame[f"d:{key}"] = frame[f"flash:{key}"] - frame[f"glm53:{key}"]
    frame = frame[spec["features_54"]].join(
        pd.read_parquet(PB115_DIR / "paired_token_features.parquet")[spec["features_61"]]
    )
    scaler = StandardScaler().fit(frame.loc[train.index])
    head = LogisticRegression(C=0.025, max_iter=1000).fit(scaler.transform(frame.loc[train.index]), train.model)
    evidence = head.predict_proba(scaler.transform(frame.loc[valid.index]))[
        :, [list(head.classes_).index(c) for c in classes]
    ]

    blend_pb115, marginal_logodds = load_pb115_functions()

    unseen = set(json.loads((PB115_DIR/'gemma4_unseen_ids.json').read_text()))
    strict = clean & np.isin(ids, list(unseen))
    assert len(ids)==540 and strict.sum()==253 and clean.sum()==436
    new = load_aligned(ART/'qwen8b_depth/s2_00135.npz', ids, classes)
    assert (new.argmax(1)==y).sum()==346
    gemma2 = load_aligned(ART/'gemma4_12b_qlora/hold540/val540_logits_e2.npz', ids, classes)
    def center(z):
        return center_self_included(z,W,alpha,w_sum,n_eff)
    znew = center(new)
    results = []
    archive = dict(ids=ids.astype(str),classes=classes,y=y,strict=strict)
    # Keep total Qwen weight fixed for replacement and 50:50 split.
    # Also try adding a seventh expert, scaling all six existing weights together.
    for tag, gemma in [('s8000',z_gemma),('hold_e2',gemma2)]:
        rest = .75*(W5[0]*zl + W5[1]*zd + W5[3]*zm + W5[4]*center(gemma/T_GEMMA)) + .25*zmb_e6
        w = .75*W5[2]
        base = rest+w*zq_r
        cases = {'old':base, 'replace':rest+w*znew/1.16,
                 'split':rest+w*(zq_r+znew/1.16)/2,
                 'replace_T1':rest+w*znew, 'split_T1':rest+w*(zq_r+znew)/2}
        for i in [5,10,15,20,25,30]:
            cases[f'add_{i}']=(1-i/100)*base+i/100*znew
        for name,z in cases.items():
            raw = sinkhorn(softmax(POE_SCALE*z,axis=1))
            p = apply_pb115(raw,evidence,classes,blend_pb115,marginal_logodds,.4)
            pred = p.argmax(1)
            if name=='old':
                baseline = pred
                if tag=='s8000':
                    assert (pred==y).sum()==410 and (raw.argmax(1)==y).sum()==383
            ok = pred==y
            wins = int((ok & (baseline!=y)).sum())
            losses = int((~ok & (baseline==y)).sum())
            ci = paired_boot_ci(y,pred,baseline,groups)
            results.append(dict(gemma=tag,variant=name,correct=int(ok.sum()),ba=ok.mean(),
                                ba436=balanced_accuracy_score(y[clean],pred[clean]),
                                ba253=balanced_accuracy_score(y[strict],pred[strict]),
                                pre_pb=int((raw.argmax(1)==y).sum()),logloss=log_loss(y,p),
                                wins=wins,losses=losses,lo=ci[0],hi=ci[1]))
            archive[tag+'_'+name]=p
    df=pd.DataFrame(results)
    df.to_csv(OUT/'comparison.csv',index=False)
    np.savez_compressed(OUT/'probs.npz',**archive)
    print(df.round(4).to_string(index=False))


if __name__=='__main__':
    main()
