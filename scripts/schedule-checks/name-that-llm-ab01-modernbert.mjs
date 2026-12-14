import {execFileSync} from 'node:child_process';
const cwd='/Users/xingzhiyu/Documents/name-llm';
const code = `
from kaggle import api
from datetime import datetime,timezone
comp="name-that-llm"
row=next((r for r in api.competition_submissions(comp,page_size=50) if "AB01-ModernBERT-S2E6-RAW" in (r.description or "")),None)
now=datetime.now(timezone.utc)
if row:
    print(row.ref, row.status.name, row.public_score)
    idle=row.status.name in ('PENDING','QUEUED','RUNNING','SUBMITTED') and now<datetime(2026,12,15,0,tzinfo=timezone.utc)
elif now>=datetime(2026,12,14,0,tzinfo=timezone.utc):
    idle=False
else:
    state=api.kernels_status("xingzhiyu111/name-that-llm-ab01-modernbert-s2e6-raw").status.name
    print(state)
    idle=state in ('QUEUED','RUNNING')
print('idle' if idle else 'ready')
`;
const result=execFileSync(cwd+'/.venv/bin/python',['-c',code],{cwd,encoding:'utf8',timeout:40000}).trim();
console.log(result);
if(!/(idle|ready)$/.test(result)) throw new Error('invalid response');
console.log('CINDY_PRECHECK_OK');
process.exitCode=result.endsWith('idle')?2:0;
