import { spawnSync } from 'node:child_process';
const {GPUHOME_SSH_HOST: host, GPUHOME_SSH_PORT: port} = process.env;
if (!host || !port) { console.error('Set GPUHOME_SSH_HOST (user@host) and GPUHOME_SSH_PORT'); process.exit(1); }
const cmd = [
  '-i', `${process.env.HOME}/.ssh/cindy`,
  '-o', 'IdentitiesOnly=yes',
  '-o', 'BatchMode=yes',
  '-o', 'ConnectTimeout=10',
  '-p', port,
  host,
  'cd /root/rivermind-data/gemini_sibling && if [ -f DONE ]; then echo STATE=DONE; tail -n 10 train.log; elif [ -f FAILED ]; then echo STATE=FAILED; tail -n 25 train.log; elif pgrep -f "[t]rain_clm.py" >/dev/null 2>&1; then now=$(date +%s); mt=$(stat -c %Y train.log 2>/dev/null || echo 0); age=$((now - mt)); gpu=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -n1 | tr -d " "); mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader | head -n1); if [ "$age" -gt 600 ]; then echo "STATE=STALLED age=${age}s gpu=${gpu}% mem=${mem}"; else echo "STATE=RUNNING age=${age}s gpu=${gpu}% mem=${mem}"; fi; tail -n 4 train.log; else echo STATE=DEAD; tail -n 25 train.log; fi'
];
const r = spawnSync('ssh', cmd, { encoding: 'utf8', timeout: 22000 });
if (r.status !== 0) {
  console.error('SSH check failed:', r.stderr || r.stdout);
  process.exit(1);
}
const out = (r.stdout || '').trim();
console.log(out);
console.log('CINDY_PRECHECK_OK');
if (/STATE=(DONE|FAILED|DEAD|STALLED)/.test(out)) {
  process.exit(0);
}
process.exit(2);
