import { spawnSync } from 'node:child_process';
const base = '/Users/xingzhiyu/Documents/name-llm';
const r = spawnSync(
  base + '/.venv/bin/python',
  ['kaggle_submission/six_model_pb115_prompt_dp_ab_kernel/submit_ab.py'],
  { cwd: base, encoding: 'utf8', timeout: 24000 }
);
if (![0, 2].includes(r.status)) {
  console.error('Kaggle status check failed:', r.stderr || r.stdout);
  process.exit(1);
}
if (r.stdout.trim()) console.log(r.stdout.trim());
console.log('CINDY_PRECHECK_OK');
process.exit(r.status);
