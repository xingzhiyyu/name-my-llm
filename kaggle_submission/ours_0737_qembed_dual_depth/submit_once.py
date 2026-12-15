"""Verify the Kaggle GPU preview version, then send at most one competition submission."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

from kagglesdk.kaggle_http_client import KaggleHttpClient

KaggleHttpClient._get_request_url = (
    lambda self, service_name, request_name: f"https://www.kaggle.com/api/v1/{service_name}/{request_name}"
)
from kaggle import api

HERE = Path(__file__).resolve().parent
META = json.loads((HERE / "kernel-metadata.json").read_text())
KERNEL = META["id"]
assert KERNEL == "xingzhiyu111/name-that-llm-0737-qembed-dual-depth"
COMP = "name-that-llm"
TAG = "OURS-0737-QEmbed-DualDepth-LinearV2"
DESC = (
    TAG
    + " | vs 59812995: Qwen8B-Embed-Depth S2 (s2_00060) replaces Native Q8 (40%) + frozen Qwen3-Emb groups, "
    + "Qwen3 & Llama3.1 Depth S2, ModernBERT (thread-fixed), DebMark Plus2, Linear V2 200k. "
    + "Keep 14B readers, GSQ 27B, Sinkhorn, PB115+GLM05, Kimi, GPT ClassLM, ATLAS."
)
MARKER = HERE / "submission_attempt.txt"


def confirmed():
    for row in api.competition_submissions(COMP, page_size=100):
        if (row.description or "").startswith(TAG):
            print(
                "Prior submission",
                row.ref,
                "FAILED" if row.error_description else row.status.name,
                row.public_score,
                row.error_description or row.description,
            )
            return True
    return False


def verify(version):
    import pandas as pd

    target = HERE / f"preview-v{version}"
    target.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target) as t:
        api.kernels_output(
            f"{KERNEL}/{version}",
            t,
            file_pattern=r"^(submission\.parquet|infer\.py|ours_runners\.py|qwen_embed_worker\.py|swap_votes\.py|debmark\.py)$",
            page_size=100,
            force=True,
        )
        paths = list(Path(t).glob("*"))
        for path in paths:
            path.replace(target / path.name)
        log_path = next(p for p in paths if p.suffix == ".log")
        assert "submission.parquet" in [p.name for p in paths]
        modules = {p.name for p in paths if p.suffix == ".py"}
        assert modules == {
            "infer.py",
            "ours_runners.py",
            "qwen_embed_worker.py",
            "swap_votes.py",
            "debmark.py",
        }
    log = "".join(row["data"] for row in json.loads((target / log_path.name).read_text()))
    for item in (
        "QEMBED_FROZEN_EMB_OK (128, 4096) (384, 4096)",
        "QEMBED_LORA_MERGED pairs=252 scale=2.0",
        "QEMBED_WORKER_OK (128, 18) nonfinite 0",
        "QEMBED_GROUPS_OK 128 ",
        "QEMBED_GROUPS_OK 384 ",
        "MBERT_WORKER_OK slot=0 batches=4",
        "MBERT_WORKER_OK slot=1 batches=4",
        "EXTENDED_PREVIEW_OK 128",
        "prefit core votes loaded",
        "gaussian head q14v5",
        "QEMBED_VOTE_OK 0.4",
        "LINEAR_V2_OK (128, 18)",
        "DEBMARK_OK (128, 18)",
        "ours_mbert done in",
        "ours_qdepth done in",
        "ours_llama_depth done in",
        "merged 224 LoRA pairs",
        "merged 252 LoRA pairs",
        "members failed: none",
        "BASE_WRITER_OK 3",
        "QEMBED_DUAL_DEPTH_SMOKE_OK",
        "Verified rows 3",
    ):
        assert item in log, item
    assert "MEMBER FAILED" not in log and "Traceback (most recent call last)" not in log
    cells = ["".join(c["source"]) for c in json.loads((HERE / META["code_file"]).read_text())["cells"]]
    for name in modules:
        source = next(c.split("\n", 1)[1] for c in cells if c.startswith("%%writefile " + name + "\n"))
        assert (target / name).read_text().strip() == source.strip(), name
    output = target / "submission.parquet"
    assert hashlib.sha256(output.read_bytes()).hexdigest() in log
    sub = pd.read_parquet(output)
    assert sub.columns.tolist() == ["id", "model"] and sub.id.tolist() == [
        "00353fb1c541",
        "005f5a9a6139",
        "0062a53d5487",
    ]
    assert sub.model.notna().all()
    print("Verified", version, sub.model.tolist(), flush=True)


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--kernel-status", action="store_true")
    action.add_argument("--verify", type=int)
    action.add_argument("--submit", type=int)
    args = parser.parse_args()
    checking = args.kernel_status or args.verify is not None
    if not checking and confirmed():
        return 0
    if not checking and MARKER.exists():
        print("Prior attempt, reconcile before any further action", MARKER.read_text())
        return 0
    state = api.kernels_status(KERNEL)
    print(KERNEL, state.status.name, (state.failure_message or "")[:500])
    if state.status.name in ("RUNNING", "QUEUED", "CANCEL_REQUESTED", "PENDING"):
        return 2
    version = args.submit or args.verify
    if version is None:
        return 0
    assert state.status.name == "COMPLETE" and version > 0
    verify(version)
    if not args.submit or confirmed():
        return 0
    left = api.competition_get_submission_limits(COMP).num_allowed_now
    print("Available", left, flush=True)
    assert left > 0
    with MARKER.open("x") as f:
        print(TAG, KERNEL, version, file=f)
    receipt = api.competition_submit_code("submission.parquet", DESC, COMP, KERNEL, version)
    with MARKER.open("a") as f:
        print(receipt, file=f)
    print("Submitted", receipt, flush=True)
    if not confirmed():
        print("Awaiting confirmation in submission history. Do not retry.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
