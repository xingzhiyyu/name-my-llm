import {execFileSync} from 'node:child_process';
const stop=Date.now()>=Date.parse('2026-12-14T07:50:00+08:00');
const status=stop?'expired':execFileSync('./.venv/bin/kaggle',['kernels','status','xingzhiyu111/name-that-llm-5mod-gptclm-dp-repair/1'],{encoding:'utf8',timeout:45000});
if(!stop && !status.includes('KernelWorkerStatus.')) throw new Error('Unknown Kaggle response');
console.log(status.trim());
console.log('CINDY_PRECHECK_OK');
process.exitCode=/\.(QUEUED|RUNNING|PENDING)/.test(status)?2:0;
