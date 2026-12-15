import {spawnSync} from 'node:child_process';
const base='/Users/xingzhiyu/Documents/name-llm';
const x=spawnSync(base+'/.venv/bin/python',['kaggle_submission/ours_wemm_llama_depth_0735/submit_once.py','--kernel-status'],{cwd:base,encoding:'utf8',timeout:24000});
if(![0,2].includes(x.status)){console.error(x.stderr || x.error || x.stdout);process.exit(1);}
console.log(x.stdout.trim());
console.log('CINDY_PRECHECK_OK');
process.exit(x.status);
