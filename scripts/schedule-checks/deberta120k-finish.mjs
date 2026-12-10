import {spawnSync} from 'node:child_process';
const result=spawnSync('/Users/xingzhiyu/Documents/name-llm/.venv/bin/kaggle',['competitions','submissions','name-that-llm'],{encoding:'utf8',timeout:15000});
const line=result.stdout?.split('\n').find(row=>row.trimStart().startsWith('59556307 '));
if(result.status!==0 || !line || !line.includes('SubmissionStatus.')){
  console.error(result.stderr || result.error || 'Submission status unavailable'); process.exit(1);
}
console.log(line);
console.log('CINDY_PRECHECK_OK');
process.exit(/SubmissionStatus\.(PENDING|RUNNING|QUEUED|IN_PROGRESS)/.test(line)?2:0);
