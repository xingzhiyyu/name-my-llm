"""Build 0.737 7-model replacement notebook: 6 self-developed voters + self-developed Nanbeige4-3B ATLAS."""
import ast
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
SRC = OUT.parent / "ours_0737_qembed_dual_depth"

meta = json.loads((SRC / "kernel-metadata.json").read_text())
nb = json.loads((SRC / meta["code_file"]).read_text())
s = ["".join(c["source"]) for c in nb["cells"]]

meta.update(
    id="xingzhiyu111/name-that-llm-0737-qembed-nanbeige-atlas",
    title="Name That LLM 0737 QEmbed Nanbeige ATLAS",
    code_file="qembed_nb_atlas.ipynb",
    is_private="true",
    enable_gpu="true",
    enable_tpu="false",
    enable_internet="false",
)
meta["dataset_sources"].remove("harshitakumari256/ntl-atlas-bundle")
meta["dataset_sources"].append("xingzhiyu111/name-that-llm-nanbeige-atlas-s1")

NB_CFG_SHA = "fdeb1781a5e1b472fb3aa795d4b63af81d99ec7b438334185c576a54e706e6b5"
NB_ADAPTER_SHA = "4eb872105a159f8fd0d5aab2bdd86f0939b86ce53f888b87772a64f4828898d9"
NB_OOF_SHA = "d490c00926859145c374533d31584067b13005a250141f6c48ec3012a5a43640"


def find_cell(needle):
    hits = [i for i, txt in enumerate(s) if needle in txt]
    assert len(hits) == 1, (needle, hits)
    return hits[0]


def replace(i, old, new):
    assert s[i].count(old) == 1, (i, old)
    s[i] = s[i].replace(old, new)


s[0] = (
    s[0].replace(
        "# Name That LLM · 0.737 QEmbed + Dual Depth + Linear V2",
        "# Name That LLM · 0.737 QEmbed + Dual Depth + Linear V2 + Nanbeige ATLAS",
    )
    + "\n7. **Nanbeige4-3B ATLAS (`step 12500`, clean 200k Open Pool)**: replaces public Qwen3-4B ATLAS (`harshitakumari256/ntl-atlas-bundle`) with our independent 18-way conditional LM and 2,699-row zero-leakage calibration archive (`+21/-6`, net `+15` on 2,699 5-fold CV).\n"
)

# 1. Update KaggleInputs.SOURCES dataset list and check_duels default path
i_in = find_cell("class KaggleInputs:")
replace(i_in, "'harshitakumari256/ntl-atlas-bundle'", "'xingzhiyu111/name-that-llm-nanbeige-atlas-s1'")
i_cd = find_cell("%%writefile check_duels.py")
replace(i_cd, '"datasets/harshitakumari256/ntl-atlas-bundle"', '"datasets/xingzhiyu111/name-that-llm-nanbeige-atlas-s1"')

# 2. Patch atlas_duel.py for Nanbeige4-3B-Base (LlamaForCausalLM, 32 layers, hidden 2560, eos_token_id=2)
i_ad = find_cell("%%writefile atlas_duel.py")
replace(
    i_ad,
    '''"""Compare two candidate authors with the public ATLAS adapter on Qwen3-4B-Base.

Checkpoint and label order: harshitakumari256/ntl-atlas-bundle v1, CC BY-SA 4.0.
Only the tensor file and the configuration are read from the adapter dataset.
The paired layout and direct likelihood calculation below are independent.
"""''',
    '''"""Compare two candidate authors with our Nanbeige4-3B ATLAS adapter.

Checkpoint and label order: xingzhiyu111/name-that-llm-nanbeige-atlas-s1 (step 12500 on clean 200k Open Pool).
"""''',
)
replace(
    i_ad,
    '''FILE_HASHES = {
    CONFIG: "7fc2a48025875946756bac4936221ea05440b6a107b445db94a4540412f43adc",
    ADAPTER: "a5af76fc6bc5f465dac26f44dfb8e1122b149312e61ec8712e425db11e03e48c",
    PUBLIC_OOF: "59088858785c577abc4d8f4f0a007cc3576521ccb9bfd41c22797e6373236798",
}''',
    f'''FILE_HASHES = {{
    CONFIG: "{NB_CFG_SHA}",
    ADAPTER: "{NB_ADAPTER_SHA}",
    PUBLIC_OOF: "{NB_OOF_SHA}",
}}''',
)
replace(
    i_ad,
    '''    if (
        model.config.model_type != "qwen3"
        or model.config.hidden_size != 2560
        or model.config.num_hidden_layers != 36
        or model.config.eos_token_id != 151643
    ):
        raise ValueError("Expected Qwen3-4B-Base")
    tokenizer = Tokenizer.from_file(str(base / "tokenizer.json"))
    if tokenizer.token_to_id("<|endoftext|>") != model.config.eos_token_id:
        raise ValueError("Tokenizer EOS mismatch")''',
    '''    if (
        model.config.model_type != "llama"
        or model.config.hidden_size != 2560
        or model.config.num_hidden_layers != 32
        or model.config.eos_token_id != 2
    ):
        raise ValueError("Expected Nanbeige4-3B-Base")
    tokenizer = Tokenizer.from_file(str(base / "tokenizer.json"))
    if tokenizer.id_to_token(2) is None:
        raise ValueError("Tokenizer EOS id 2 missing")''',
)

# 3. Patch duel_apply.py folders() to point at xingzhiyu111/name-that-llm-nanbeige-atlas-s1
i_da = find_cell("%%writefile duel_apply.py")
replace(
    i_da,
    '''def folders(root):
    """Find only the two expected public mounts."""
    slug = "ntl-atlas-bundle"
    adapter = next(
        p for p in (root / "datasets/harshitakumari256" / slug, root / slug) if p.is_dir()
    )
    for name, expected in (
        ("atlas_config.json", "7fc2a48025875946756bac4936221ea05440b6a107b445db94a4540412f43adc"),
        ("oof_all.parquet", "59088858785c577abc4d8f4f0a007cc3576521ccb9bfd41c22797e6373236798"),
    ):
        if hashlib.sha256((adapter / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unrecognized ATLAS asset {name}")
    if (adapter / "atlas_trainable.safetensors").stat().st_size != 518202304:
        raise ValueError("Missing full adapter")
    bases = [
        p.parent
        for p in root.rglob("tokenizer.json")
        if "/qwen-3/transformers/4b-base/1/" in str(p).lower()
    ]
    if len(bases) != 1:
        raise ValueError("Expected one Qwen3-4B-Base model")
    return bases[0], adapter''',
    f'''def folders(root):
    """Find our self-developed Nanbeige4-3B ATLAS bundle (base + adapter + 2699-row OOF)."""
    slug = "name-that-llm-nanbeige-atlas-s1"
    bundle = next(
        p for p in (root / "datasets/xingzhiyu111" / slug, root / slug) if p.is_dir()
    )
    for name, expected in (
        ("atlas_config.json", "{NB_CFG_SHA}"),
        ("oof_all.parquet", "{NB_OOF_SHA}"),
    ):
        if hashlib.sha256((bundle / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unrecognized Nanbeige ATLAS asset {{name}}")
    if (bundle / "atlas_trainable.safetensors").stat().st_size != 125221360:
        raise ValueError("Missing Nanbeige ATLAS adapter")
    if (bundle / "model.safetensors").stat().st_size != 7867308040:
        raise ValueError("Missing Nanbeige4-3B-Base weights")
    return bundle, bundle''',
)

# 4. Enhance FAST_COMMIT smoke test to run live FP16 GPU scoring with Nanbeige ATLAS in a 600s-bounded subprocess!
i_sm = find_cell("QEMBED_DUAL_DEPTH_SMOKE_OK")
s[i_sm] = '''if FAST_COMMIT:
    import json, subprocess, sys
    from duel_apply import folders, sizes
    import atlas_rules
    from tokenizers import Tokenizer

    _nb_base, _nb_adapter = folders(Path("/kaggle/input"))
    _nb_cfg = json.loads((_nb_adapter / "atlas_config.json").read_text())
    _nb_tok = Tokenizer.from_file(str(_nb_base / "tokenizer.json"))
    _tr_df, _ll_tr, _y_tr = atlas_rules.read_train(
        Path(DATA) / "train.csv", _nb_adapter / "oof_all.parquet", VALID_LABELS, _nb_cfg["labels"]
    )
    _tr_len = sizes(_nb_tok, _tr_df)
    _moments = atlas_rules.fit_pairs(_ll_tr, _y_tr, _tr_len)
    print("NANBEIGE_ATLAS_FIT_OK", _ll_tr.shape, _moments[0].shape, flush=True)

    # Live FP16 GPU smoke test of Nanbeige4-3B ATLAS in a bounded subprocess (same path as duel_worker.py)
    _smoke_py = """
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
import atlas_duel
t0 = time.monotonic()
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
base, adapter, data = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
reader, tok, _ = atlas_duel.load(base, adapter, "cuda:0")
demo = pd.read_csv(data / "test.csv", dtype={"id": str})
seqs = atlas_duel.encode(tok, demo.text.fillna("").tolist(), reader.eos, reader.max_tokens)
sc = reader.score(seqs, [[0, 1], [5, 6], [11, 12]])
assert sc.shape == (3, 2) and np.isfinite(sc).all() and (sc < -0.1).all() and (sc > -15.0).all(), sc
print("NANBEIGE_ATLAS_GPU_OK", np.round(sc, 4).tolist(), "seconds", round(time.monotonic() - t0, 1), flush=True)
"""
    _res = subprocess.run(
        [sys.executable, "-u", "-c", _smoke_py, str(_nb_base), str(_nb_adapter), str(DATA)],
        check=True,
        timeout=600,
        env=dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false"),
    )

    assert USE_KIMI and USE_ATLAS and GLM_OFFSET == 0.50
    assert len(MODELS) == 8
    help_text = subprocess.check_output([sys.executable, "v1_stage.py", "--help"], text=True)
    assert "--glm-offset" in help_text
    print("QEMBED_NB_ATLAS_SMOKE_OK", flush=True)
'''

for idx, c in enumerate(nb["cells"]):
    c["source"] = s[idx].splitlines(True)
    if c["cell_type"] == "code":
        c["outputs"] = []
        c["execution_count"] = None
        body = s[idx]
        if body.startswith("%%writefile "):
            name, body = body.split("\n", 1)
            if name.endswith(".json"):
                json.loads(body)
            else:
                ast.parse(body, filename=name)
        else:
            ast.parse(body, filename=f"cell_{idx}")

code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
assert "ntl-atlas-bundle" not in code and "ntl-atlas-bundle" not in str(meta)
assert "name-that-llm-nanbeige-atlas-s1" in code and "name-that-llm-nanbeige-atlas-s1" in str(meta)

(OUT / meta["code_file"]).write_text(json.dumps(nb, indent=1, ensure_ascii=False))
(OUT / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
print(meta["id"], len(nb["cells"]), "cells", len(meta["dataset_sources"]), "datasets", len(meta["model_sources"]), "models")
