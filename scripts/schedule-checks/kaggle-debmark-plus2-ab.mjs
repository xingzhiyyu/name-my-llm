import {spawnSync} from 'node:child_process';
const base='/Users/xingzhiyu/Documents/name-llm';
const r=spawnSync(base+'/.venv/bin/python',['deberta_marked/submit_ab.py'],{cwd:base,encoding:'utf8',timeout:24000});
if(![0,2].includes(r.status)){ console.error('Kaggle status could not be verified');process.exit(1); }
console.log(r.stdout.trim());
console.log('CINDY_PRECHECK_OK');
process.exit(r.status);
