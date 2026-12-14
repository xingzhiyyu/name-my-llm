"""Idempotent checker and single-shot submitter for the PromptDP A/B Kaggle kernel (vs 59764446, 0.651)."""
import argparse
from pathlib import Path
from kaggle import api

COMPETITION = "name-that-llm"
KERNEL = "xingzhiyu111/name-that-llm-6mod-pb115-promptdp-ab"
TAG = "AB-59764446-PromptDP-t022-w075"
MARKER = Path(__file__).resolve().parent / "submission_attempt.txt"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--submit", type=int, metavar="NOTEBOOK_VERSION")
    args = p.parse_args()

    submissions = api.competition_submissions(COMPETITION)
    for row in submissions:
        if TAG in (row.description or "") or KERNEL in (row.url or ""):
            print("PromptDP A/B submission:", row.ref, row.status.name, row.public_score, row.url)
            return 2 if row.status.name in ("PENDING", "RUNNING", "QUEUED", "SUBMITTED") else 0

    if MARKER.exists():
        print("Submission attempt marker exists; check remote before retrying:", MARKER.read_text().strip())
        return 0

    state = api.kernels_status(KERNEL).status.name
    print("Kaggle PromptDP A/B kernel:", state)
    if state in ("QUEUED", "RUNNING", "CANCEL_REQUESTED"):
        return 2
    if state != "COMPLETE":
        return 0

    files = [f for f in api.kernels_list_files(KERNEL).files if f.name == "submission.parquet" and f.size > 0]
    assert len(files) == 1, f"Missing submission.parquet in kernel output: {files}"
    limits = api.competition_get_submission_limits(COMPETITION)
    print("Output verified (submission.parquet present). Remaining submissions today:", limits.num_allowed_now)
    if args.submit is None:
        return 0

    assert args.submit > 0 and limits.num_allowed_now > 0
    assert any(
        int(s.ref) == 59764446 and abs(float(s.public_score) - 0.651) < 1e-6 and s.submitted_by == "xingzhiyu111"
        for s in submissions
    ), "Baseline 59764446 (0.651) verification failed"

    MARKER.parent.mkdir(parents=True, exist_ok=True)
    with MARKER.open("x") as f:
        print(KERNEL, args.submit, file=f)

    desc = (
        f"{TAG} | Strict A/B vs 59764446 (0.651): identical 6-Model + PB115 Mix, "
        "adding ONLY Stage-3 Sparse AvgLink (tau=0.22, min_mean=0.20) + Exact 2^18 Prompt DP (T=1.0, w=0.75; CV 463/540=0.8574)"
    )
    resp = api.competition_submit_code("submission.parquet", desc, COMPETITION, KERNEL, args.submit)
    print("Submitted:", resp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
