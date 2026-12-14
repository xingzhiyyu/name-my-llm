"""Check Kaggle preview and submit this ablation once, only with explicit --submit."""
import argparse
import json
from pathlib import Path
from kaggle import api

HERE = Path(__file__).resolve().parent
KERNEL = json.loads((HERE/'kernel-metadata.json').read_text())['id']
COMP = 'name-that-llm'
TAG = 'AB-59812995-NoEmbed-NoKimi'
DESC = TAG + ' | SuperPot 0.735 without Native Qwen3-Embedding-8B votes or grouping (TF-IDF fallback), no Kimi-K3 INT3 reader or shared queue. Keep GSQ, GLM05, ATLAS, GPT ClassLM and Ours3.'
MARKER = HERE/'submission_attempt.txt'

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--submit', type=int, metavar='VERSION')
    args = parser.parse_args()
    for row in api.competition_submissions(COMP, page_size=100):
        if (row.description or '').startswith(TAG):
            print('Confirmed:', row.ref, row.status.name, row.public_score, row.description)
            return 0
    st = api.kernels_status(KERNEL)
    print(KERNEL, st.status.name, st.failure_message or '')
    if st.status.name in ('RUNNING','QUEUED','PENDING','CANCEL_REQUESTED'):
        return 2
    if st.status.name != 'COMPLETE':
        return 1
    if not args.submit:
        return 0
    assert args.submit > 0
    target = HERE / f'preview-v{args.submit}'
    target.mkdir(exist_ok=True)
    api.kernels_output(f'{KERNEL}/{args.submit}', str(target), file_pattern=r'^(submission\.parquet|infer\.py)$', page_size=100, force=True)
    log = (target / (KERNEL.split('/')[-1]+'.log')).read_text()
    for msg in ('NO_EMBED_NO_KIMI_OK','FAST_COMMIT SMOKE TEST PASSED','Verified rows 3','members failed: none'):
        assert msg in log, msg
    assert (target/'submission.parquet').stat().st_size > 0
    infer = (target/'infer.py').read_text()
    assert 'native_stage' not in infer and 'group_embed' not in infer and 'kimi-k3' in infer
    assert api.competition_get_submission_limits(COMP).num_allowed_now > 0
    with MARKER.open('x') as f:
        print(KERNEL, args.submit, file=f)
    receipt = api.competition_submit_code('submission.parquet', DESC, COMP, KERNEL, args.submit)
    print('Submitted:',receipt)
    with MARKER.open('a') as f:
        print(receipt,file=f)
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
