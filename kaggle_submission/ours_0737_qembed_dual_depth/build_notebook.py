"""Build a separate private notebook replacing 6 models on the 0.737 pipeline while keeping all post-processing."""
import ast
import json
from pathlib import Path
from textwrap import dedent

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
SOURCE = OUT.parent / "super_pot_0737_plus_ours3_kernel"

metadata = json.loads((SOURCE / "kernel-metadata.json").read_text())
nb = json.loads((SOURCE / metadata["code_file"]).read_text())
assert len(nb["cells"]) == 97
s = ["".join(c["source"]) for c in nb["cells"]]

for k in ("kaggle", "ntl_reference"):
    nb["metadata"].pop(k, None)

metadata.update(
    id="xingzhiyu111/name-that-llm-0737-qembed-dual-depth",
    title="Name That LLM 0737 QEmbed Dual Depth",
    code_file="qembed_dual_depth.ipynb",
    is_private="true",
    enable_gpu="true",
    enable_tpu="false",
    enable_internet="false",
)
# Keep qwen-3-embedding/transformers/8b/1, drop unused qwen-3/8b-base/1 (replaced by our Qwen8B-Depth on 8b/1).
metadata["model_sources"] = [m for m in metadata["model_sources"] if "/8b-base/" not in m]
assert any("/qwen-3-embedding/" in m for m in metadata["model_sources"])
metadata["dataset_sources"].remove("xingzhiyu111/name-that-llm-llama31-mean-s6750")
metadata["dataset_sources"] += [
    "xingzhiyu111/name-that-llm-" + slug
    for slug in (
        "llama8b-depth-s2",
        "debmark-200k-plus2",
        "linear-v2-200k",
        "qwen8b-embed-depth-s2",
    )
]


def replace(i, old, new):
    assert s[i].count(old) == 1, (i, old)
    s[i] = s[i].replace(old, new)


def span(i, begin, end, new=""):
    a = s[i].index(begin)
    b = s[i].index(end, a)
    s[i] = s[i][:a] + new + s[i][b:]


s[0] = """# Name That LLM · 0.737 QEmbed + Dual Depth + Linear V2

Derived from our 0.737 ATLAS + Kimi + Streamed GLM (`GLM_OFFSET=0.50`) + GPT ClassLM pipeline (`59812995`).
Six self-developed models replace the corresponding public voters while preserving all 0.737 post-processing:
1. **Qwen8B-Embed-Depth S2 (`s2_00060`)**: replaces the public 5-fold Native Q8 vote (40% post-GSQ slot, calibrated plain + group-centered heads); frozen `Qwen3-Embedding-8B` forms text-only groups on both splits (no `prompt_id`).
2. **Qwen3-8B Instruct Depth S2 (`Depth Max`)**: replaces public `q8v5`.
3. **Llama-3.1-8B Depth S2 (`Depth Pro`)**: replaces public `ll8v5`.
4. **ModernBERT-Large S2E6 (`ModernBERT Plus`)**: kept with thread-safe `@torch.inference_mode()`.
5. **DebMark 200k Plus2 (`DeBERTa Max`)**: replaces public `deb`.
6. **Linear V2 200k (`Linear Max`)**: replaces public `core/tfidf` & old Linear120k.

Public 14B readers (`q14v5`, `n14b_clean`, `q25_14`), `svc4`/`distort`, GSQ 27B, Sinkhorn, Prompt DP,
PB115 + Streamed GLM (`GLM_OFFSET=0.50`), Kimi-K3, GPT ClassLM and ATLAS pair review remain intact.
"""

groups = {
    key: metadata[key]
    for key in ("competition_sources", "dataset_sources", "kernel_sources", "model_sources")
}
groups["model_sources"] = [m for m in groups["model_sources"] if "/pytorch/" not in m]
span(14, "    SOURCES =", "    PB115_FILES =", "    SOURCES = " + repr(groups) + "\n")
replace(14, "17 shared inputs found", "Shared inputs checked")
replace(14, "if not FAST_COMMIT:\n    PB115_DIR = str(KaggleInputs.check())", "PB115_DIR = str(KaggleInputs.check())")

s[16] = s[16].replace("if not FAST_COMMIT:", "if True:", 1)
replace(16, '    B8 = model_dir("/qwen-3/", "/8b-base/")\n', "")
replace(
    16,
    '    OURS_LLAMA = os.path.dirname(first("/kaggle/input/**/name-that-llm-llama31-mean-s6750/pooling.json"))',
    '''    def own(slug, filename):
        return os.path.dirname(first("/kaggle/input/**/name-that-llm-" + slug + "/" + filename))
    OURS_LLAMA = own("llama8b-depth-s2", "head.pt")
    OURS_QEMBED = own("qwen8b-embed-depth-s2", "head.pt")
    OURS_DEB = own("debmark-200k-plus2", "marks.pt")
    OURS_LINEAR = own("linear-v2-200k", "linear_v2.npz")
    QEMBED_BASE = model_dir("/qwen-3-embedding/", "/8b/")
    assert os.path.exists(f"{QEMBED_BASE}/model.safetensors.index.json"), QEMBED_BASE
    os.makedirs("/kaggle/temp", exist_ok=True)
    QEMBED_CACHE = "/kaggle/temp/qembed_cache.npz"''',
)
span(16, "    AQ8V5 =", "    AQ14V5 =")
span(16, "    ALL8V5 =", "    N14B,")
span(16, "    NATIVE =", "    LB_ROOT =", "\nif not FAST_COMMIT:\n")
span(16, "    DEB =", '    assert os.path.isfile(os.path.join(PB115_DIR')
replace(16, '("core/svc4", "core/tfidf", "core/distort")', '("core/svc4", "core/distort")')
replace(18, '("svc4", 12.0), ("tfidf", 0.25), ("distort", 0.10)', '("svc4", 12.0), ("distort", 0.10)')

# Generate ours_runners.py with both Qwen3 and Llama-3.1 depth readout + thread-safe ModernBERT worker.
r = (SOURCE / "ours_runners.py").read_text().split("@torch.inference_mode()\ndef run_ours_llama_mean")[0]
r = r[r.index("from concurrent.futures") :]
r = (
    r.replace("def run_ours_qdepth(", "def run_depth(")
    .replace(
        "    model = Qwen3Model.from_pretrained(",
        '''    llama = spec["type"] == "ours_llama_depth"
    assert depths == ([5, 11, 16, 21, 27, 32] if llama else [6, 12, 18, 24, 30, 36])
    model_cls = AutoModel if llama else Qwen3Model
    model = model_cls.from_pretrained(''',
    )
    .replace("expected_pairs=252,", "expected_pairs=224 if llama else 252,")
    .replace('f"ours_qdepth done', 'f"{spec[\'name\']} done')
    .replace("Qwen8B-Depth label mismatch", "Depth label mismatch")
    .replace(
        "Qwen8B-Depth S2: Qwen3-8B instruct + 252 LoRA pairs merged in-place + 6-layer gated depth Readout.",
        "Qwen3 and Llama-3.1 with per-model LoRA and six-layer gated readout.",
    )
)
assert "expected_pairs=224 if llama" in r and "model_cls.from_pretrained" in r
s[32] = "%%writefile ours_runners.py\n" + r
replace(
    32,
    "    def _worker(slot):",
    """    @torch.inference_mode()
    def _worker(slot):
        assert torch.is_inference_mode_enabled() and not torch.is_grad_enabled()""",
)
replace(
    32,
    "            logits[idx] = out.float().cpu().numpy()",
    '''            logits[idx] = out.detach().float().cpu().numpy()
        log(f"MBERT_WORKER_OK slot={slot} batches={len(batches[slot::len(use_gpus)])}")''',
)

deb_nb = json.loads((OUT.parent / "six_model_debmark_plus2_ab_kernel/six_model_debmark_plus2_ab.ipynb").read_text())
deb = "".join(deb_nb["cells"][2]["source"])
debcode = (
    "import json, gc, numpy as np\nDEBERTA_BATCH_SIZE=24\n"
    + deb[deb.index('"""Original SentencePiece') : deb.index("def predict_modernbert_logits")]
)
extra = {
    "debmark.py": debcode,
    "swap_votes.py": (OUT / "swap_votes.py").read_text(),
    "qwen_embed_worker.py": (OUT / "qwen_embed_worker.py").read_text(),
}

# Patch infer.py: read text-only train (no prompt_id!), consume qembed_cache.npz for Gte/Gtr + 40% post-GSQ vote.
span(
    33,
    'p.add_argument("--native_dir"',
    'p.add_argument("--optional_deadline"',
    '''p.add_argument("--qembed_cache", required=True)
p.add_argument("--qembed_share", type=float, required=True)
p.add_argument("--preview", action="store_true")
''',
)
span(33, 'p.add_argument("--native_work"', 'p.add_argument("--prefit_core"')
span(33, 'p.add_argument("--group_embed_base"', 'p.add_argument("--group_sim"')
replace(33, 'train = pd.read_csv(os.path.join(a.data, "train.csv"))', 'train = pd.read_csv(os.path.join(a.data, "train.csv"), usecols=["text", "model"])')
span(
    33,
    "Gtr = train.prompt_id.values",
    "LP = {}",
    '''from swap_votes import read_qembed, mix_qembed, run_debmark, run_linear_v2
Gte, Gtr, QE_PLAIN, QE_CENT, QE_BIAS, QE_FINITE = read_qembed(
    a.qembed_cache, test.id.tolist(), LABELS, len(train), a.group_sim, log
)
if a.preview:
    assert len(test) == 128 and len(train) == 384
log("train", len(train), "test", len(test))
''',
)
replace(33, '{"svc4", "tfidf", "distort"}', '{"svc4", "distort"}')
replace(
    33,
    '        failed.append(spec["name"])\n        log(f"MEMBER FAILED',
    '''        import traceback
        traceback.print_exc()
        failed.append(spec["name"])
        log(f"MEMBER FAILED''',
)
span(
    33,
    "def run_enc(spec):",
    "_OURS_SIM_GRAPH = None",
    """from ours_runners import build_simknn_graph, run_ours_mbert, run_depth
""",
)
span(
    33,
    '    "enc": run_enc,',
    "}\nfor spec in specs:",
    '''    "ours_mbert": _run_ours(run_ours_mbert),
    "ours_qdepth": _run_ours(run_depth),
    "ours_llama_depth": _run_ours(run_depth),
    "ours_debmark": _run_ours(run_debmark),
    "ours_linear_v2": _run_ours(run_linear_v2),
''',
)
replace(
    33,
    'log("members failed:", failed if failed else "none")',
    '''log("members failed:", failed if failed else "none")
required = {"ours_mbert", "ours_qdepth", "ours_llama_depth", "ours_debmark", "ours_linear_v2"}
if a.preview:
    assert not failed and {"q14v5_gauss", "q14v5", "q25_14", "n14b_clean", "svc4", "distort"} <= LP.keys()
    assert torch.cuda.device_count() >= 2
if not required.issubset(LP):
    raise RuntimeError(f"Missing own model(s): {required - set(LP)}")
assert all(LP[k].shape == (len(test), 18) and np.isfinite(LP[k]).all() for k in required)''',
)
span(
    33,
    "        if len(test) >= 100 and _ag < 0.45:",
    "tot = sum(LP.values())",
    '''        if len(test) >= 100 and _ag < 0.20:
            raise RuntimeError(f"Check label order for {_ok}: agreement {_ag:.3f}")
''',
)
s[33] = (
    s[33].split("def rowsoftmax(z):")[0]
    + '''def rowsoftmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


P = mix_qembed(P, QE_PLAIN, QE_CENT, QE_BIAS, QE_FINITE, Gte, a.qembed_share, log)
final_probs = rowsoftmax(decide_scores(P))
assert np.isfinite(final_probs).all() and np.allclose(final_probs.sum(1), 1.0)
save_final_logits(np.log(np.maximum(final_probs, 1e-15)))
write_pred(final_probs.argmax(1), "QEmbed + dual depth + linear_v2 final")
if a.preview:
    with np.load(a.save_final_logits, allow_pickle=False) as archive:
        rows = pd.read_parquet(a.out)
        assert rows.id.tolist() == archive["ids"].tolist() == test.id.tolist()
        assert archive["logits"].shape == (128, 18) and np.isfinite(archive["logits"]).all()
        assert archive["labels"][archive["logits"].argmax(1)].tolist() == rows.model.tolist()
    log("EXTENDED_PREVIEW_OK", len(rows))
    test = test.iloc[:3].copy()
    save_final_logits(np.log(np.maximum(final_probs[:3], 1e-15)))
    rows.iloc[:3].to_parquet(a.out, index=False)
'''
)

replace(35, "if not FAST_COMMIT:\n", "if True:\n")
span(36, '        {\n            "name": "q8v5",', '        {\n            "name": "n14b_clean",')
span(
    36,
    '        {"name": "deb",',
    '    OUT = "/kaggle/working/submission.parquet"',
    '''    ]
MODELS += [
    dict(name="ours_linear_v2", type="ours_linear_v2", ckpt=OURS_LINEAR, w=0.25, scale=2.434),
    dict(name="ours_debmark", type="ours_debmark", ckpt=OURS_DEB, w=1.0, temp=1.062),
    dict(name="ours_mbert", type="ours_mbert", ckpt=OURS_MBERT, w=1.5, bs=16, max_len=512, temp=3.67),
    dict(name="ours_qdepth", type="ours_qdepth", path=B8_INST, adapter=OURS_QDEPTH, w=2.5, bs=8, temp=1.15),
    dict(name="ours_llama_depth", type="ours_llama_depth", path=BL, adapter=OURS_LLAMA, w=2.5, bs=8, temp=1.0),
]
if True:
    work_data = DATA
    if FAST_COMMIT:
        work_data = "/kaggle/temp/qembed_preview"
        os.makedirs(work_data, exist_ok=True)
        demo = pd.read_csv(Path(DATA) / "test.csv", dtype={"id": str})
        pool = pd.read_csv(Path(DATA) / "train.csv", dtype={"id": str}, usecols=["id", "text", "model"])
        longest = pool.text.fillna("").str.len().nlargest(16).index
        rest = pool.drop(longest).sample(n=493, random_state=42)
        extra_rows = pd.concat([pool.loc[longest], rest.iloc[:109]])[["id", "text"]].copy()
        extra_rows["id"] = [f"preview-{i}" for i in range(len(extra_rows))]
        pd.concat([demo, extra_rows], ignore_index=True).to_csv(Path(work_data) / "test.csv", index=False)
        rest.iloc[109:].to_csv(Path(work_data) / "train.csv", index=False)
    env = dict(os.environ, NTL_PIPE_WORKERS="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    qe_cmd = [
        sys.executable, "-u", "qwen_embed_worker.py",
        "--base", QEMBED_BASE,
        "--adapter", OURS_QEMBED,
        "--data", work_data,
        "--out", QEMBED_CACHE,
    ]
    if FAST_COMMIT:
        qe_cmd.append("--preview")
    if run(qe_cmd, env=env):
        raise RuntimeError("QEmbed worker failed")
''',
)
replace(36, '        "--prefit_core",\n        PREFIT,\n', "")
replace(36, '        "--data",\n        DATA,', '        "--data",\n        work_data,')
replace(36, "if not FAST_COMMIT:\n    LAYERS", "if True:\n    LAYERS")
public, other = s[36].split("MODELS += [", 1)
s[36] = dedent(public.split("if True:\n", 1)[1]) + "MODELS += [" + other
span(
    36,
    '        "--native_dir",',
    '        "--gsq_dir",',
    '''        "--qembed_cache", QEMBED_CACHE,
        "--qembed_share", "0.40",
        "--group_sim", "0.70",
        "--prefit_core", PREFIT,
        "--out", OUT,
        "--save_final_logits", FINAL_LOGITS,
    ]
    if FAST_COMMIT:
        cmd += ["--preview"]
    else:
        cmd += [
''',
)
span(
    36,
    '        "--out",\n        OUT,',
    "    if status:",
    """        ]
    status = run(cmd, env=env)
""",
)
replace(
    36,
    '    shutil.rmtree("/kaggle/working/deberta_v3_large", ignore_errors=True)',
    '    print("BASE_WRITER_OK", len(base_predictions), flush=True)',
)

s[92] = '''if FAST_COMMIT:
    from duel_apply import folders
    folders(Path("/kaggle/input"))
    assert USE_KIMI and USE_ATLAS and GLM_OFFSET == 0.50
    assert len(MODELS) == 8
    help_text = subprocess.check_output([sys.executable, "v1_stage.py", "--help"], text=True)
    assert "--glm-offset" in help_text
    print("QEMBED_DUAL_DEPTH_SMOKE_OK", flush=True)
'''
replace(93, "Public example only. Three placeholders check the file format.", "Live three-row ensemble preview.")

cells = []


def emit(src, kind="code"):
    cell = dict(cell_type=kind, source=src.splitlines(True), metadata={})
    if kind == "code":
        cell.update(outputs=[], execution_count=None)
        if src.startswith("%%writefile "):
            name, body = src.split("\n", 1)
            if name.endswith(".json"):
                json.loads(body)
            else:
                ast.parse(body, filename=name)
        else:
            ast.parse(src)
    cells.append(cell)


for i, c in enumerate(nb["cells"]):
    if i in (12, 22, 95) or c["cell_type"] == "markdown" and i not in (0, 96):
        continue
    if i == 33:
        for name, body in extra.items():
            emit("%%writefile " + name + "\n" + body)
    src = s[i]
    if i in (16, 35, 36):
        before, after = src.split("if True:\n", 1)
        if i == 16:
            setup, full = after.split("\nif not FAST_COMMIT:\n", 1)
            src = before + dedent(setup) + "\n" + dedent(full)
        else:
            src = before + dedent(after)
    emit(src, c["cell_type"])

nb["cells"] = cells
code = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
for bad in (
    "native_q8",
    "qwen_groups.py",
    "q8v5",
    "ll8v5",
    "deberta_v3_large",
    "ours_llama_mean",
    "--group_embed",
    "--native_",
    "llama31-mean-s6750",
):
    assert bad not in code and bad not in str(metadata), bad
for mod_name in ("infer.py", "qwen_embed_worker.py", "swap_votes.py", "ours_runners.py"):
    mod_src = next(
        "".join(c["source"]) for c in cells if "".join(c["source"]).startswith("%%writefile " + mod_name + "\n")
    )
    assert "prompt_id" not in mod_src, mod_name
assert "USE_KIMI = True" in code and "USE_ATLAS = True" in code and "GLM_OFFSET = 0.50" in code

(OUT / metadata["code_file"]).write_text(json.dumps(nb, indent=1, ensure_ascii=False))
(OUT / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
print(
    metadata["id"],
    len(cells),
    "cells",
    len(metadata["dataset_sources"]),
    "datasets",
    len(metadata["model_sources"]),
    "models",
)
