import os, sys, time, gc, argparse, json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch
from pipe import pipelined, spans_devices

LABELS = [
    "claude-fable-5",
    "claude-opus-4-6",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "glm-5.3",
    "glm-5.3-flash",
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    "kimi-k3",
    "qwen3.8-max",
]
L2I = {l: i for i, l in enumerate(LABELS)}

p = argparse.ArgumentParser()
p.add_argument("--data", required=True)
p.add_argument("--models", required=True)
p.add_argument("--out", default="submission.parquet")
p.add_argument("--save_final_logits", default="")
p.add_argument("--adapt_thr", type=float, default=0.15)
p.add_argument("--adapt_w", type=float, default=0.0)
p.add_argument("--sk_div", type=int, default=1)
p.add_argument("--sinkhorn", type=float, default=0.0)
p.add_argument("--sinkhorn_target_mix", type=float, default=0.35)
p.add_argument("--save_lp", default="")
p.add_argument("--optional_deadline", type=float, default=0.0)
p.add_argument("--prefit_core", default="")
p.add_argument("--gsq_dir", default="")
p.add_argument("--gsq_share", type=float, default=0.0)
p.add_argument("--gsq_deadline", type=float, default=0.0)
p.add_argument("--gsq_timeout", type=float, default=0.0)
p.add_argument("--gsq_work", default="/kaggle/temp/gsq")
p.add_argument("--gsq_min_agree", type=float, default=0.30)
p.add_argument("--mix_from", type=int, default=10)
a = p.parse_args()
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
T0 = time.time()


def log(*x):
    print(f"[{time.time() - T0:7.0f}s]", *x, flush=True)


train = pd.read_csv(os.path.join(a.data, "train.csv"))
test = pd.read_csv(os.path.join(a.data, "test.csv"), dtype={"id": str})
train["text"] = train.text.fillna("")
test["text"] = test.text.fillna("")
y = train.model.map(L2I).values
Gtr = train.prompt_id.values
log("train", len(train), "test", len(test))

from prompt_groups import capped_agglo
from sklearn.feature_extraction.text import TfidfVectorizer

try:
    v = TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=2, max_df=0.05)
    Xc = v.fit_transform(test.text.values)
    Gte = capped_agglo((Xc @ Xc.T).toarray(), 18, a.adapt_thr)
except ValueError as e:
    log("clustering fallback:", e)
    Gte = np.arange(len(test))
log(
    "test clusters",
    len(np.unique(Gte)),
    "sizes",
    np.bincount(np.bincount(Gte)[np.bincount(Gte) > 0]).tolist(),
)

LP = {}
if a.prefit_core:
    from ntl660_readout import core_votes

    _pv = core_votes(a.prefit_core, test.text.tolist())
    assert set(_pv) == {"svc4", "tfidf", "distort"} and all(
        v.shape == (len(test), 18) and np.isfinite(v).all() for v in _pv.values()
    )
    LP.update(_pv)
    log("prefit core votes loaded", {k: round(float(abs(v).max()), 2) for k, v in _pv.items()})
from transformers import AutoTokenizer, AutoModel


@torch.no_grad()
def l24_predict(spec, texts, groups=None, train_texts=None):
    from transformers import AutoConfig
    from safetensors.torch import load_file
    from concurrent.futures import ThreadPoolExecutor

    adapters = spec.get("adapters") or [spec["adapter"]]
    aw = spec.get("adapter_weights")
    if aw is None or len(aw) != len(adapters):
        aw = [1.0 / len(adapters)] * len(adapters)
    tok = AutoTokenizer.from_pretrained(spec["path"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    cfg = AutoConfig.from_pretrained(spec["path"])
    tc = cfg.text_config if hasattr(cfg, "text_config") else cfg
    tc.num_hidden_layers = spec["keep"]
    tc.use_cache = False
    if getattr(tc, "layer_types", None) is not None:
        tc.layer_types = tc.layer_types[: spec["keep"]]
    _ms = []
    if spec.get("dp") and torch.cuda.device_count() >= 2:
        try:
            for _d in range(2):
                _ms.append(
                    AutoModel.from_pretrained(
                        spec["path"], config=cfg, dtype=torch.float16, device_map={"": _d}
                    ).eval()
                )
                for _n in ("vision_tower", "multi_modal_projector"):
                    if getattr(_ms[-1], _n, None) is not None:
                        setattr(_ms[-1], _n, None)
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(_d)
                _ms[-1](
                    input_ids=torch.full(
                        (spec.get("bs", 16), spec.get("max_len", 384)),
                        tok.pad_token_id,
                        device=f"cuda:{_d}",
                    ),
                    output_hidden_states=True,
                    use_cache=False,
                )
                assert torch.cuda.max_memory_allocated(_d) < torch.cuda.get_device_properties(
                    _d
                ).total_memory - (1 << 30), "under 1 GiB to spare"
        except Exception as _e:
            log(f"  l24 {spec['name']}: one split copy instead of one per GPU ({_e!r:.80})")
            _ms = []
        gc.collect()
        torch.cuda.empty_cache()
    if not _ms:
        _ms = [
            AutoModel.from_pretrained(
                spec["path"], config=cfg, dtype=torch.float16, device_map="auto"
            ).eval()
        ]
    m = _ms[0]
    if spec.get("no_final_norm"):
        for _m in _ms:
            _m.norm = torch.nn.Identity()
    mods = dict(m.named_modules())
    L = spec["layers"]
    _mods = [dict(_m.named_modules()) for _m in _ms]
    _eos = spec.get("eos_id")
    _tk = lambda tx: [
        x + ([_eos] if _eos is not None else [])
        for x in tok(
            list(tx),
            truncation=True,
            max_length=spec.get("max_len", 384) - (1 if _eos is not None else 0),
        )["input_ids"]
    ]
    enc = _tk(texts)
    bs = spec.get("bs", 16)

    def lsm(z):
        return (
            z
            - z.max(1, keepdims=True)
            - np.log(np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True))
        )

    P_acc, C_acc = 0.0, 0.0
    FEATS = None
    OVF = [0, 0]
    if train_texts is not None:
        enc_tr = _tk(train_texts)

    def featurize(enc_, norms, hid):
        order_ = np.argsort([len(x) for x in enc_])
        Z_ = np.zeros((len(enc_), hid * len(L)), np.float32)
        batches = [order_[i : i + bs] for i in range(0, len(order_), bs)]

        def feats(mm, b, check=True):
            dev = next(mm.parameters()).device
            width = max(len(enc_[j]) for j in b)
            ids = torch.full((len(b), width), tok.pad_token_id)
            att = torch.zeros((len(b), width), dtype=torch.long)
            for r, j in enumerate(b):
                ids[r, : len(enc_[j])] = torch.tensor(enc_[j])
                att[r, : len(enc_[j])] = 1
            with torch.no_grad():
                hs = mm(
                    input_ids=ids.to(dev),
                    attention_mask=att.to(dev),
                    output_hidden_states=True,
                    use_cache=False,
                ).hidden_states
                if check and not all(torch.isfinite(hs[l]).all() for l in L):
                    return None
                mask = att.unsqueeze(-1).float()
                mask[:, 0] = 0
                mg = {d_: mask.to(d_) for d_ in {hs[l].device for l in L}}
                return torch.cat(
                    [
                        nm(
                            (
                                (hs[l].float() * mg[hs[l].device]).sum(1) / mg[hs[l].device].sum(1)
                            ).cpu()
                        )
                        for l, nm in zip(L, norms)
                    ],
                    -1,
                ).numpy()

        def put(b, r):
            Z_[b] = r

        def checked(k, b):
            mm = _ms[k]
            r = feats(mm, b)
            if r is None:
                mm.to(torch.bfloat16)
                r = feats(mm, b, check=False)
                mm.to(torch.float16)
                OVF[k] += 1
            put(b, r)

        def run_copy(k, n):
            for b in batches[k::n]:
                checked(k, b)

        if len(_ms) == 1:
            if spans_devices(_ms[0]):
                pipelined(
                    batches,
                    lambda b: feats(_ms[0], b),
                    put,
                    lambda b: checked(0, b),
                    workers=2,
                    tag="l24 " + spec["name"],
                    log=log,
                )
            else:
                for b in batches:
                    checked(0, b)
        else:
            try:
                with ThreadPoolExecutor(len(_ms)) as _ex:
                    for _f in [_ex.submit(run_copy, k, len(_ms)) for k in range(len(_ms))]:
                        _f.result()
            except Exception as _e:
                log(
                    f"  l24 {spec['name']}: two-copy pass failed ({_e!r:.80}), one copy from here on"
                )
                del _ms[1:], _mods[1:]
                gc.collect()
                torch.cuda.empty_cache()
                for b in batches:
                    checked(0, b)
        return Z_

    for ai, ad in enumerate(adapters):
        adp = (
            os.path.join(ad, "adapter")
            if os.path.exists(os.path.join(ad, "adapter", "adapter_config.json"))
            else ad
        )
        acfg = json.load(open(os.path.join(adp, "adapter_config.json")))
        scale = acfg["lora_alpha"] / acfg["r"]
        sd = load_file(os.path.join(adp, "adapter_model.safetensors"))
        deltas = []
        for k, v in sd.items():
            if ".lora_A." not in k:
                continue
            name = k.replace("base_model.model.", "", 1).split(".lora_A.")[0]
            if name not in mods and ("model." + name) in mods:
                name = "model." + name
            B = sd[k.replace(".lora_A.", ".lora_B.")]
            for _md in _mods:
                W = _md[name].weight
                W += ((B.to(W.device, torch.float32) @ v.to(W.device, torch.float32)) * scale).to(
                    W.dtype
                )
                deltas.append((W, B, v))
        if os.path.exists(os.path.join(ad, "heads.pt")):
            H = torch.load(os.path.join(ad, "heads.pt"), map_location="cpu", weights_only=True)
        else:
            H = dict(load_file(os.path.join(ad, "heads.safetensors")))
        if os.path.exists(os.path.join(ad, "meta.json")):
            _lab = json.load(open(os.path.join(ad, "meta.json")))["labels"]
            _perm = [_lab.index(l) for l in LABELS]
            for _p in ("plain", "centered"):
                H[f"{_p}.weight"] = H[f"{_p}.weight"][_perm]
                H[f"{_p}.bias"] = H[f"{_p}.bias"][_perm]
        hid = H["norms.0.weight"].shape[0]
        norms = [torch.nn.LayerNorm(hid) for _ in L]
        for i, nm in enumerate(norms):
            nm.load_state_dict({"weight": H[f"norms.{i}.weight"], "bias": H[f"norms.{i}.bias"]})
        Z = featurize(enc, norms, hid)
        if train_texts is not None and ai == len(adapters) - 1:
            FEATS = (Z.copy(), featurize(enc_tr, norms, hid))
        for W, B, A_ in deltas:
            W -= ((B.to(W.device, torch.float32) @ A_.to(W.device, torch.float32)) * scale).to(
                W.dtype
            )
        torch.cuda.empty_cache()
        del deltas, sd
        gc.collect()
        hd = lambda p, X: lsm(
            X @ H[f"{p}.weight"].float().numpy().T + H[f"{p}.bias"].float().numpy()
        )
        P_acc = P_acc + hd("plain", Z) * aw[ai]
        if groups is not None:
            Zc = Z.copy()
            for g in np.unique(groups):
                ii = groups == g
                Zc[ii] -= Zc[ii].mean(0)
            C_acc = C_acc + hd("centered", Zc) * aw[ai]
        log(
            f"  l24 {spec['name']}: adapter {os.path.basename(ad)} done (bf16 redo batches {sum(OVF)})"
        )
    del m, mods
    _ms.clear()
    _mods.clear()
    gc.collect()
    torch.cuda.empty_cache()
    if train_texts is not None:
        return P_acc, (C_acc if groups is not None else None), FEATS
    return P_acc, (C_acc if groups is not None else None)


def gpu_mem():
    return " ".join(
        f"gpu{i}:{torch.cuda.memory_allocated(i) / 1e9:.1f}GB"
        for i in range(torch.cuda.device_count())
    )


specs = json.loads(a.models)
failed = []


def run_l24(spec):
    log("l24", spec["name"])
    out = {}
    if spec.get("gauss", 0) > 0:
        plain, cent, (Zte_g, Ztr_g) = l24_predict(
            spec, test.text.values, Gte if a.adapt_w > 0 else None, train_texts=train.text.values
        )
        import gauss as _ga

        prm = _ga.fit(
            Ztr_g,
            y,
            Gtr,
            dict(
                red="wpca",
                d=128,
                se_shrink="lw",
                sp_shrink="lw",
                lam_floor=1e-4,
                n_exact=5,
                mix_from=a.mix_from,
                iters=5,
                repel=True,
                sp_scale=1.0,
            ),
        )
        prm["T1"] = prm["Tg"] = 3.0
        _sz = np.bincount(Gte)[Gte]
        log("Rows with mixed prompt posteriors", int(((_sz >= a.mix_from) & (_sz <= 18)).sum()))
        _rows = (_sz >= 2) & (_sz <= 18)
        _q = _ga.scores(Ztr_g[[0, 1]], np.zeros(2, dtype=int), prm)
        assert np.allclose(np.exp(_q).sum(1), 1)
        _G = np.zeros((len(test), 18))
        if _rows.any():
            _G[_rows] = _ga.scores(Zte_g[_rows], np.unique(Gte[_rows], return_inverse=True)[1], prm)
        out[spec["name"] + "_gauss"] = _G * spec["gauss"]
        log(
            f"  gaussian head {spec['name']}: {int(_rows.sum())} grouped test rows, weight {spec['gauss']}"
        )
    else:
        plain, cent = l24_predict(spec, test.text.values, Gte if a.adapt_w > 0 else None)
    out[spec["name"]] = plain * spec.get("w", 1.0)
    if cent is not None:
        rows = np.bincount(Gte)[Gte] >= 2
        out[spec["name"] + "_twin"] = (
            np.where(rows[:, None], cent, 0.0)
            * a.adapt_w
            * spec.get("w", 1.0)
            * spec.get("twin", 1.0)
        )
    LP.update(out)


def run_enc(spec):
    log("enc", spec["name"])
    from safetensors.torch import load_file as _lf

    _ck = spec["ckpt"]
    _meta = json.load(open(os.path.join(_ck, "meta.json")))
    _perm = [_meta["labels"].index(l) for l in LABELS]
    _hd = _lf(os.path.join(_ck, "head.safetensors"))
    _W = _hd["weight"].float().numpy()[_perm]
    _b = _hd["bias"].float().numpy()[_perm]
    _etok = AutoTokenizer.from_pretrained(os.path.join(_ck, "encoder"))
    _enc = (
        AutoModel.from_pretrained(os.path.join(_ck, "encoder"), dtype=torch.float32)
        .to("cuda:0")
        .eval()
    )
    _ids = _etok(list(test.text.values), truncation=True, max_length=_meta["max_len"])["input_ids"]
    _ord = np.argsort([len(x) for x in _ids], kind="stable")
    Z_ = np.zeros((len(_ids), _enc.config.hidden_size), np.float32)
    with torch.inference_mode():
        for _s in range(0, len(_ord), 32):
            _idx = _ord[_s : _s + 32]
            _bt = _etok.pad({"input_ids": [_ids[i] for i in _idx]}, return_tensors="pt").to("cuda:0")
            _m = _bt["attention_mask"].unsqueeze(-1).float()
            Z_[_idx] = (
                ((_enc(**_bt).last_hidden_state * _m).sum(1) / _m.sum(1).clamp(min=1)).cpu().numpy()
            )
    del _enc
    _zz = Z_ @ _W.T + _b
    LP[spec["name"]] = (
        _zz
        - _zz.max(1, keepdims=True)
        - np.log(np.exp(_zz - _zz.max(1, keepdims=True)).sum(1, keepdims=True))
    ) * spec.get("w", 1.0)


from ours_runners import build_simknn_graph, run_ours_mbert, run_ours_qdepth, run_ours_llama_mean
_OURS_SIM_GRAPH = None

def _get_ours_sim_graph():
    global _OURS_SIM_GRAPH
    if _OURS_SIM_GRAPH is None:
        _OURS_SIM_GRAPH = build_simknn_graph(test.text.tolist(), log=log)
    return _OURS_SIM_GRAPH

def _run_ours(fn):
    def _wrap(spec):
        log(spec["type"], spec["name"])
        LP[spec["name"]] = fn(spec, test.text.values, LABELS, _get_ours_sim_graph(), log=log)
    return _wrap

RUNNERS = {
    "l24": run_l24,
    "enc": run_enc,
    "ours_mbert": _run_ours(run_ours_mbert),
    "ours_qdepth": _run_ours(run_ours_qdepth),
    "ours_llama_mean": _run_ours(run_ours_llama_mean),
}
for spec in specs:
    if spec.get("optional") and a.optional_deadline and time.time() > a.optional_deadline:
        log("MEMBER SKIPPED (time):", spec["name"])
        failed.append(spec["name"])
        continue
    try:
        RUNNERS[spec["type"]](spec)
    except Exception as _e:
        failed.append(spec["name"])
        log(f"MEMBER FAILED {spec['name']}: {_e!r}")
    gc.collect()
    torch.cuda.empty_cache()
    log(spec["name"], "done", gpu_mem())
log("members failed:", failed if failed else "none")

# Agreement sanity check for our custom orthogonal members vs public LP blend
_pub_keys = [k for k in LP if not k.startswith("ours_")]
_ours_keys = [k for k in list(LP) if k.startswith("ours_")]
if _pub_keys and _ours_keys:
    _pub_pred = sum(LP[k] for k in _pub_keys).argmax(1)
    for _ok in _ours_keys:
        _ag = float((LP[_ok].argmax(1) == _pub_pred).mean())
        log(f"agreement {_ok} vs public base: {_ag:.3f}")
        if len(test) >= 100 and _ag < 0.45:
            log(f"DROPPING {_ok}: agreement {_ag:.3f} < 0.45")
            del LP[_ok]
tot = sum(LP.values())
if a.save_lp:
    np.save(a.save_lp, tot)


def blend(terms):
    total = sum(terms.values())
    active = sum(abs(v).max() > 0 for v in terms.values())
    lpn = total / max(1, active) if a.sk_div else total
    P = np.exp(lpn - lpn.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    return P


def decide_scores(P):
    Q = P.copy()
    rho = float(np.clip(a.sinkhorn_target_mix, 0.0, 1.0))
    marg = np.clip(P.mean(0), 1e-6, None)
    marg /= marg.sum()
    prior = np.bincount(y, minlength=18).astype(np.float64) + 1.0
    prior /= prior.sum()
    target = np.clip((1.0 - rho) * marg + rho * prior, 1e-6, None)
    target /= target.sum()
    for _ in range(100):
        Q *= (len(Q) * target[None, :]) / np.clip(Q.sum(0, keepdims=True), 1e-12, None)
        Q /= np.clip(Q.sum(1, keepdims=True), 1e-12, None)
    return (1 - a.sinkhorn) * np.log(P + 1e-12) + a.sinkhorn * np.log(Q + 1e-12)


def decide(P):
    return decide_scores(P).argmax(1)


def save_final_logits(z):
    if a.save_final_logits:
        np.savez(
            a.save_final_logits,
            ids=test.id.astype(str).values.astype("U"),
            labels=np.array(LABELS),
            logits=np.asarray(z, dtype=np.float64),
        )


def write_pred(pred, tag):
    sub = pd.DataFrame({"id": test.id.values, "model": [LABELS[i] for i in pred]})
    assert sub.model.isin(LABELS).all() and sub.id.is_unique and len(sub) == len(test)
    sub.to_parquet(a.out, index=False)
    log(f"wrote {tag}", sub.model.value_counts().to_dict())


def write(P, tag):
    save_final_logits(decide_scores(P))
    write_pred(decide(P), tag)


P = blend(LP)
write(P, "base blend")


if a.gsq_share > 0 and a.gsq_dir:
    if a.gsq_deadline and time.time() > a.gsq_deadline:
        log("GSQ SKIPPED: not enough time left")
    else:
        try:
            import gsq_stage as _gs
            import shutil as _sh

            _sh.rmtree("/tmp/llama-3.1", ignore_errors=True)
            gc.collect()
            torch.cuda.empty_cache()
            Q27 = _gs.run(
                a.gsq_dir,
                test["id"].astype(str).tolist(),
                test.text.tolist(),
                Gte,
                a.gsq_work,
                LABELS,
                log,
                a.gsq_timeout or None,
            )
            _agree = float((Q27.argmax(1) == P.argmax(1)).mean())
            log(f"GSQ 27B agreement with the blend {_agree:.3f}")
            if _agree < a.gsq_min_agree:
                raise RuntimeError(
                    f"GSQ agreement {_agree:.3f} below {a.gsq_min_agree}: refusing to use it"
                )
            P = (1 - a.gsq_share) * P + a.gsq_share * Q27
            P /= P.sum(1, keepdims=True)
            write(P, "blend with GSQ 27B")
        except Exception as _e:
            log("GSQ SKIPPED:", repr(_e))


def rowsoftmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)
