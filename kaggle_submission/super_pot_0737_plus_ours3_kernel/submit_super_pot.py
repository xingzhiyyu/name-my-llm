"""Idempotent checker and single-shot submitter for our combined 0.737 + Ours3 Kaggle kernel."""

import argparse
from pathlib import Path
from kaggle import api

COMPETITION = "name-that-llm"
KERNEL = "xingzhiyu111/name-that-llm-0737-atlas-glm05-ours3"
TAG = "SuperPot-0737-ATLAS-GLM05-Ours3"
MARKER = Path(__file__).resolve().parent / "submission_attempt.txt"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--submit", type=int, metavar="NOTEBOOK_VERSION")
    args = p.parse_args()

    submissions = api.competition_submissions(COMPETITION)
    for row in submissions:
        if TAG in (row.description or "") or KERNEL in (row.url or ""):
            print("SuperPot submission:", row.ref, row.status.name, row.public_score, row.url)
            return 2 if row.status.name in ("PENDING", "RUNNING", "QUEUED", "SUBMITTED") else 0

    st = api.kernels_status(KERNEL)
    state = st.status.name
    print("Kaggle SuperPot kernel:", state, getattr(st, "failure_message", "") or "")
    if state in ("QUEUED", "RUNNING", "CANCEL_REQUESTED"):
        return 2
    if state != "COMPLETE":
        return 1

    files = [f for f in api.kernels_list_files(KERNEL, page_size=100).files if f.name == "submission.parquet" and f.size > 0]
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
        f"{TAG} | 0.737 ATLAS + Kimi + Streamed GLM INT4/Flash (GLM_OFFSET=0.50) + GPT-4 ClassLM + "
        "Our 3 Orthogonal Models in Stage-1 LP (ModernBERT-L S2E6 w=1.5 + Qwen8B-Depth S2 w=2.5 + Llama3.1-S6750 w=1.5, SimKNN)"
    )
    resp = api.competition_submit_code("submission.parquet", desc, COMPETITION, KERNEL, args.submit)
    print("Submitted:", resp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
