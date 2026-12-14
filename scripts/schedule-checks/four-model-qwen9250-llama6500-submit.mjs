import { spawnSync } from 'node:child_process';
const res = spawnSync(
  '/Users/xingzhiyu/Documents/name-llm/.venv/bin/kaggle',
  ['kernels', 'status', 'xingzhiyu111/name-that-llm-4model-qwen9250-llama6500-t1v2'],
  { encoding: 'utf8', timeout: 20000 }
);
const out = (res.stdout || '').trim();
if (res.status !== 0 || !out || !out.includes('KernelWorkerStatus.')) {
  console.error(res.stderr || res.error || 'Kernel status unavailable');
  process.exit(1);
}
console.log(out);
console.log('CINDY_PRECHECK_OK');
process.exit(/KernelWorkerStatus\.(QUEUED|RUNNING|CANCEL_REQUESTED)/.test(out) ? 2 : 0);
