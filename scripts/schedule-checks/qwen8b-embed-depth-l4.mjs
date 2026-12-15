import { execFileSync } from 'node:child_process';
import { homedir } from 'node:os';
import { join } from 'node:path';

const cli = join(homedir(), '.local/bin/colab');
const s = 'ntl-q8embed-a100';
const instance = 'gpu-a100-s-ass1c0-1k59cetv9psny';
const key = '/tmp/ntl_q8embed_a100_key';

const input = `from pathlib import Path
import json, math, re, time

def check():
    p = Path('/content/train.log')
    d = Path('/content/qwen_embed_depth_run')
    m = d / 'metrics.jsonl'
    a = [json.loads(x) for x in m.read_text().splitlines() if x.strip()] if m.exists() else []
    if not p.exists():
        print('Q8EMBED waiting for trainer')
        return
    log = p.read_text()
    rows = [(int(g[0]), int(g[1]), float(g[2])) for g in re.findall(r'stage=(\\d+) step=(\\d+)/\\d+ loss=([^\\s]+)', log)]
    last_stage, last_step, last_loss = rows[-1] if rows else (0, 0, float('nan'))
    recent5 = [r[2] for r in rows[-5:]]
    avg5 = sum(recent5) / len(recent5) if recent5 else float('nan')
    loss_bad = any(not math.isfinite(v) for v in recent5) or (last_stage == 1 and last_step >= 200 and avg5 >= 2.75)
    if len(rows) >= 10:
        prev5 = sum(r[2] for r in rows[-10:-5]) / 5
        if math.isfinite(avg5) and math.isfinite(prev5) and avg5 - prev5 > 0.9:
            loss_bad = True
    flag = d / 'reported_count'
    n = int(flag.read_text()) if flag.exists() else 0
    f200 = d / 'reported_step200'
    early200 = last_stage == 1 and last_step >= 200 and not f200.exists()
    step_txt = (d / 'step.txt').read_text().strip() if (d / 'step.txt').exists() else '0 0'
    ckpt_parts = step_txt.split()
    ckpt_stage, ckpt_step = (int(ckpt_parts[0]), int(ckpt_parts[1])) if len(ckpt_parts) == 2 and ckpt_parts[0].isdigit() else (0, 0)
    fsync = d / 'synced_step'
    synced_step = int(fsync.read_text()) if fsync.exists() else 0
    sync1000 = ckpt_stage == 1 and ckpt_step >= synced_step + 1000
    last = (log.splitlines() or ['startup'])[-1][:120]
    print(f'Q8EMBED evals={len(a)} ckpt={step_txt} avg5={avg5:.4f} {last}')
    stale = time.time() - p.stat().st_mtime > 900
    done = (d / 'done.json').exists()
    err = 'Traceback' in log or 'RuntimeError' in log
    if early200 or sync1000 or loss_bad or len(a) > n or done or err or stale:
        print('REPORT_Q8EMBED',
              f'early200={early200}', f'sync1000={sync1000}', f'loss_bad={loss_bad}', f'done={done}', f'err={err}', f'stale={stale}',
              f'recent5={[round(x,4) for x in recent5]}',
              [(r['name'], round(r['balanced_accuracy'], 5), round(r.get('blend50_ba', r['balanced_accuracy']), 5), round(r['loss'], 4)) for r in a])
        if len(a) > n:
            flag.write_text(str(len(a)))
        if early200:
            f200.write_text(str(last_step))
        if sync1000:
            fsync.write_text(str(ckpt_step))
check()
`;

try {
  if (!execFileSync(cli, ['status', '-s', s], { encoding: 'utf8', timeout: 8000, stdio: 'pipe' }).includes(instance)) {
    throw new Error('instance mismatch');
  }
  // Keep Colab Jupyter kernel active every 15m so VM is never idle-reaped at 90m.
  try {
    execFileSync(cli, ['exec', '-s', s, '--timeout', '15'], {
      input: 'import time; print("KA", int(time.time()))\n',
      encoding: 'utf8', timeout: 20000, stdio: 'pipe',
    });
  } catch {
    // Non-fatal; SSH check below verifies live status.
  }
  const r = execFileSync(cli, ['ssh', '-s', s, '-i', key, '--', 'python -'], {
    input, encoding: 'utf8', timeout: 20000, stdio: 'pipe',
  });
  if (!r.includes('Q8EMBED ')) throw new Error('bad output');
  console.log(r.slice(-560));
  console.log('CINDY_PRECHECK_OK');
  process.exit(r.includes('REPORT_Q8EMBED') ? 0 : 2);
} catch {
  console.log('Check Qwen8B-Embed A100 connection');
  process.exit(0);
}
