import { spawnSync } from 'node:child_process';
const base = '/Users/xingzhiyu/Documents/name-llm';
const res = spawnSync(
  base + '/.venv/bin/python',
  ['kaggle_submission/ours_0737_qembed_dual_depth/submit_once.py', '--kernel-status'],
  { cwd: base, encoding: 'utf8', timeout: 25000 }
);
if (![0, 2].includes(res.status)) {
  console.error(res.stderr || res.error || res.stdout);
  process.exit(1);
}
if (res.stdout) console.log(res.stdout.trim());
console.log('CINDY_PRECHECK_OK');
process.exit(res.status);
