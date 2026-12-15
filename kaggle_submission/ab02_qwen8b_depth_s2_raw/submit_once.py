"""Idempotent checker and single-shot submitter for AB02 Qwen8B-Depth S2 RAW."""

import argparse
from pathlib import Path
from kaggle import api

COMPETITION = "name-that-llm"
KERNEL = "xingzhiyu111/name-that-llm-ab02-qwen8b-depth-s2-raw"
TAG = "AB02-Qwen8B-Depth-S2-RAW"
MARKER = Path(__file__).resolve().parent / "submission_attempt.txt"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--submit", type=int, metavar="NOTEBOOK_VERSION")
    args = p.parse_args()

    submissions = api.competition_submissions(COMPETITION, page_size=50)
    for row in submissions:
        if TAG in (row.description or "") or KERNEL in (row.url or ""):
            print("AB02 submission:", row.ref, row.status.name, row.public_score, row.url)
            return 2 if row.status.name in ("PENDING", "RUNNING", "QUEUED", "SUBMITTED") else 0

    st = api.kernels_status(KERNEL)
    state = st.status.name
    print("Kaggle AB02 kernel:", state, getattr(st, "failure_message", "") or "")
    if state in ("QUEUED", "RUNNING", "CANCEL_REQUESTED"):
        return 2
    if state != "COMPLETE":
        return 1

    files = [
        f
        for f in api.kernels_list_files(KERNEL, page_size=100).files
        if f.name == "submission.parquet" and f.size > 0
    ]
    assert len(files) == 1, f"Missing submission.parquet in kernel output: {files}"
    limits = api.competition_get_submission_limits(COMPETITION)
    print("Output verified (submission.parquet present). Remaining submissions today:", limits.num_allowed_now)
    if args.submit is None:
        return 0

    if MARKER.exists():
        print("Submission attempt marker exists; check remote before retrying:", MARKER.read_text().strip())
        return 0

    assert args.submit > 0 and limits.num_allowed_now > 0
    MARKER.parent.mkdir(parents=True, exist_ok=True)
    with MARKER.open("x") as f:
        print(KERNEL, args.submit, file=f)

    desc = (
        f"{TAG} | Qwen3-8B + 252 LoRA merged + 6-layer gated depth readout S2 (s2_00135), "
        "FP16 SDPA 1024 tokens (768+256), raw argmax only. No postprocessing or other models. "
        "Local 346/540 (64.07%)."
    )
    resp = api.competition_submit_code("submission.parquet", desc, COMPETITION, KERNEL, args.submit)
    print("Submitted:", resp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
