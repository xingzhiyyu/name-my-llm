import { execFileSync } from 'node:child_process';
import { homedir } from 'node:os';
import { join } from 'node:path';

const cli = join(homedir(), '.local/bin/colab');
const s = 'ntl-debmark-s2-t4';
const instance = 'gpu-t4-s-usw4a0-d0cndkmzlbom';

const pyCheck = `from pathlib import Path
import json, math, re, time

root = Path('/content/debmark_large_dsw')
d = root / 'run'
p = root / 'train.log'
l = root / 'launch_s2.log'
print('KA', int(time.time()))
if not p.exists():
    ltail = l.read_text().splitlines()[-1][:120] if l.exists() and l.read_text().strip() else 'waiting_for_pull_s1'
    inc = list(Path('/content/pull_tmp').glob('*.incomplete')) if Path('/content/pull_tmp').exists() else []
    inc_info = f'{inc[0].name}:{inc[0].stat().st_size}' if inc else 'none'
    pull_stale = bool(inc and (time.time() - inc[0].stat().st_mtime > 180))
    pull_err = l.exists() and any(k in l.read_text() for k in ('MISSING_FILE', 'Traceback', 'Error'))
    print('DEBMARK waiting_for_stage2', ltail, inc_info)
    if pull_err or pull_stale:
        print('REPORT_DEBMARK', f'launch_err={pull_err}', f'pull_stale={pull_stale}', inc_info)
    raise SystemExit(0)

log = p.read_text()
m = d / 'metrics.jsonl'
a = [json.loads(x) for x in m.read_text().splitlines() if x.strip()] if m.exists() else []
rows = [
    (int(g[0]), int(g[1]), int(g[2]), float(g[3]), float(g[4]), float(g[5]))
    for g in re.findall(r'stage=(\\d+) step=(\\d+)/(\\d+).*?loss=([^\\s]+).*?peakGiB=([^\\s]+).*?sec/step=([^\\s]+)', log)
]
last_stage, last_step, last_total, last_loss, last_peak, last_sec = rows[-1] if rows else (2, 0, 363, float('nan'), 0.0, 0.0)
recent5 = [r[3] for r in rows[-5:]]
avg5 = sum(recent5) / len(recent5) if recent5 else float('nan')
loss_bad = any(not math.isfinite(v) for v in recent5)
if len(rows) >= 10:
    prev5 = sum(r[3] for r in rows[-10:-5]) / 5
    if math.isfinite(avg5) and math.isfinite(prev5) and avg5 - prev5 > 1.2:
        loss_bad = True

d.mkdir(parents=True, exist_ok=True)
flag = d / 'reported_count_s2'
n = int(flag.read_text()) if flag.exists() else 5

prog = json.loads((d / 'progress.json').read_text()) if (d / 'progress.json').exists() else {}
ckpt_stage = int(prog.get('stage', 0))
ckpt_step = int(prog.get('step', 0))

last_line = (log.splitlines() or ['startup'])[-1][:140]
stale = time.time() - p.stat().st_mtime > 480
done = (d / 'done.json').exists()
err = any(k in log for k in ('Traceback', 'RuntimeError', 'FloatingPointError', 'OutOfMemoryError', 'CUDA out of memory'))
print(f'DEBMARK evals={len(a)} ckpt={ckpt_stage}:{ckpt_step} avg5={avg5:.4f} sec={last_sec:.2f} peak={last_peak:.2f} {last_line}')

if loss_bad or len(a) > n or done or err or stale:
    print(
        'REPORT_DEBMARK',
        f'loss_bad={loss_bad}', f'done={done}', f'err={err}', f'stale={stale}',
        f'stage={last_stage}', f'step={last_step}/{last_total}',
        f'recent5={[round(x, 4) for x in recent5]}',
        [(r['name'], round(r['mixed']['ba'], 5), round(r['plain']['ba'], 5), round(r['mixed']['loss'], 4)) for r in a if r['name'].startswith('s2_')],
    )
    if len(a) > n:
        flag.write_text(str(len(a)))
`;

function runColab(args, input) {
  let lastErr;
  for (let i = 0; i < 2; i++) {
    try {
      return execFileSync(cli, args, { input, encoding: 'utf8', timeout: 25000, stdio: 'pipe' });
    } catch (e) {
      lastErr = e;
    }
  }
  throw lastErr;
}

try {
  const st = runColab(['status', '-s', s]);
  if (!st.includes(instance)) {
    console.log('DEBMARK instance missing or changed:', st.trim().slice(0, 200));
    console.log('CINDY_PRECHECK_OK');
    process.exit(0);
  }
  const r = runColab(['exec', '-s', s, '--timeout', '20'], pyCheck);
  if (!r.includes('DEBMARK ')) {
    console.log('Unexpected colab exec output:', r.slice(-300));
    process.exit(0);
  }
  console.log(r.slice(-600));
  console.log('CINDY_PRECHECK_OK');
  process.exit(r.includes('REPORT_DEBMARK') ? 0 : 2);
} catch (err) {
  console.log('Check DebMark S2 T4 connection:', String(err?.message || err).slice(0, 200));
  process.exit(0);
}
