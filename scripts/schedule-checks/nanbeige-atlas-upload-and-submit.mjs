import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
const base = '/Users/xingzhiyu/Documents/name-llm';
const pushJson = base + '/kaggle_submission/ours_0737_qembed_dual_depth_nb_atlas/push.json';
if (!existsSync(pushJson)) {
  const ds = spawnSync(
    base + '/.venv/bin/python',
    [
      '-c',
      `from kaggle import api
try:
    st = str(api.dataset_status('xingzhiyu111/name-that-llm-nanbeige-atlas-s1')).lower()
    print('DATASET_STATUS', st)
    raise SystemExit(0 if st in ('ready', 'error') else 2)
except Exception as e:
    msg = str(e)
    print('DATASET_WAIT', type(e).__name__, msg[:120])
    raise SystemExit(2 if '403' in msg or 'pending' in msg.lower() else 1)`
    ],
    { cwd: base, encoding: 'utf8', timeout: 25000 }
  );
  if (![0, 2].includes(ds.status)) {
    console.error(ds.stderr || ds.stdout || ds.error);
    process.exit(1);
  }
  if (ds.stdout) console.log(ds.stdout.trim());
  console.log('CINDY_PRECHECK_OK');
  process.exit(ds.status);
}
const res = spawnSync(
  base + '/.venv/bin/python',
  ['kaggle_submission/ours_0737_qembed_dual_depth_nb_atlas/submit_once.py', '--kernel-status'],
  { cwd: base, encoding: 'utf8', timeout: 25000 }
);
if (![0, 2].includes(res.status)) {
  console.error(res.stderr || res.error || res.stdout);
  process.exit(1);
}
if (res.stdout) console.log(res.stdout.trim());
console.log('CINDY_PRECHECK_OK');
process.exit(res.status);
