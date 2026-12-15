import { spawnSync } from 'node:child_process';
const root = '/Users/xingzhiyu/Documents/name-llm';
const p = spawnSync(
  root + '/.venv/bin/python',
  ['kaggle_submission/ab02_qwen8b_depth_s2_raw/submit_once.py'],
  { cwd: root, encoding: 'utf8', timeout: 30000 }
);
if (p.status !== 0 && p.status !== 2 && !(p.status === 1 && / (ERROR|CANCELLED|FAILED)\b/.test(p.stdout))) {
  console.error(p.stderr || p.error || p.stdout);
  process.exit(1);
}
console.log(p.stdout.trim());
console.log('CINDY_PRECHECK_OK');
process.exit(p.status === 2 ? 2 : 0);
