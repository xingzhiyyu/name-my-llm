"""One submission for the DebMark B run. With no --submit, only checks remote state."""
import argparse
from pathlib import Path
from kaggle import api

competition='name-that-llm'
kernel='xingzhiyu111/name-that-llm-6mod-debmark-plus2-ab'
tag='AB-59764446-DebMark12500'
marker=Path(__file__).resolve().parents[1]/'artifacts/deberta_marked/ab_59764446.attempt'
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--submit',type=int,metavar='NOTEBOOK_VERSION')
    args=p.parse_args()
    submissions=api.competition_submissions(competition)
    for row in submissions:
        if tag in (row.description or '') or kernel in (row.url or ''):
            print('B submission',row.ref,row.status.name,row.public_score,row.url)
            return 2 if row.status.name in ('PENDING','RUNNING','QUEUED','SUBMITTED') else 0
    if marker.exists():
        print('Check existing submission attempt before retrying')
        return 0
    state=api.kernels_status(kernel).status.name
    print('Kaggle B notebook',state)
    if state in ('QUEUED','RUNNING','CANCEL_REQUESTED'):
        return 2
    if state!='COMPLETE':return 0
    output=[f for f in api.kernels_list_files(kernel).files if f.name=='submission.parquet' and f.size>0]
    assert len(output)==1
    limits=api.competition_get_submission_limits(competition)
    print('Output present, remaining submissions:',limits.num_allowed_now)
    if args.submit is None:return 0
    assert args.submit>0 and limits.num_allowed_now>0
    assert any(int(s.ref)==59764446 and float(s.public_score)==.651 and s.submitted_by=='xingzhiyu111' for s in submissions)
    marker.parent.mkdir(parents=True,exist_ok=True)
    with marker.open('x') as f:print(kernel,args.submit,file=f)
    response=api.competition_submit_code('submission.parquet',tag+' | 6-model PB115, swap only DeBERTa 120k for marked 200k +2',competition,kernel,args.submit)
    print(response)
    return 0

if __name__=='__main__':
    raise SystemExit(main())
