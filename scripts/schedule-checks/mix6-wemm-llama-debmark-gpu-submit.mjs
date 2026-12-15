import {spawnSync} from 'node:child_process';
const base='/Users/xingzhiyu/Documents/name-llm';
import {existsSync} from 'node:fs';
if(!existsSync(base+'/kaggle_submission/mix6_wemm_llama_debmark/push.json')){
 const z=spawnSync(base+'/.venv/bin/python',['-c',`from kaggle import api
ss=[api.kernels_status("xingzhiyu111/name-that-llm-"+suffix).status.name for suffix in ("mix6-llama-depth-debmark","wemm-dual-depth-0735")]
print(ss)
exit(2 if all(x in ("RUNNING","QUEUED","PENDING") for x in ss) else 0)`],{cwd:base,encoding:'utf8',timeout:25000});
 if(![0,2].includes(z.status)){console.error(z.stderr||z.error);process.exit(1)}
 console.log(z.stdout.trim());console.log('CINDY_PRECHECK_OK');process.exit(z.status);
}
const x=spawnSync(base+'/.venv/bin/python',['kaggle_submission/mix6_wemm_llama_debmark/submit_once.py'],{cwd:base,encoding:'utf8',timeout:26000});
if(![0,2].includes(x.status)){console.error(x.stderr || x.error || x.stdout);process.exit(1);}
console.log(x.stdout.trim());
console.log('CINDY_PRECHECK_OK');
process.exit(x.status);
