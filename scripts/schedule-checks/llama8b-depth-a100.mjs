import { execFileSync } from 'node:child_process';
import { homedir } from 'node:os';
import { join } from 'node:path';

const cli = join(homedir(), '.local/bin/colab');
const s = 'ntl-llama-depth-a100';
const instance = 'gpu-a100-s-usc1c0-ia5lb51k4uqi';
const key = '/tmp/ntl_llama_depth_key';

const input = `from pathlib import Path
import json, math, re, time

def check():
    p = Path('/content/train.log')
    d = Path('/content/llama_depth_run')
    m = d / 'metrics.jsonl'
    a = [json.loads(x) for x in m.read_text().splitlines() if x.strip()] if m.exists() else []
    if not p.exists():
        print('LLAMA waiting for trainer')
        b = Path('/content/base.log')
        if b.exists() and ('Traceback' in b.read_text() or 'Error:' in b.read_text()):
            print('REPORT_LLAMA base_error')
        return
    log = p.read_text()
    rows = [(int(g[0]), int(g[1]), float(g[2])) for g in re.findall(r'stage=(\\d+) step=(\\d+)/\\d+ loss=([^\\s]+)', log)]
    last_stage, last_step, last_loss = rows[-1] if rows else (0, 0, float('nan'))
    recent5 = [r[2] for r in rows[-5:]]
    avg5 = sum(recent5) / len(recent5) if recent5 else float('nan')
    loss_bad = any(not math.isfinite(v) for v in recent5) or (last_stage == 1 and last_step >= 200 and avg5 >= 2.65)
    if len(rows) >= 10:
        prev5 = sum(r[2] for r in rows[-10:-5]) / 5
        if math.isfinite(avg5) and math.isfinite(prev5) and avg5 - prev5 > 0.9:
            loss_bad = True
    flag = d / 'reported_count'
    n = int(flag.read_text()) if flag.exists() else 0
    f200 = d / 'reported_step200'
    early200 = last_stage == 1 and last_step >= 200 and not f200.exists()
    step = (d / 'step.txt').read_text().strip() if (d / 'step.txt').exists() else 'none'
    last = (log.splitlines() or ['startup'])[-1][:120]
    print(f'LLAMA evals={len(a)} ckpt={step} avg5={avg5:.4f} {last}')
    stale = time.time() - p.stat().st_mtime > 900
    done = (d / 'done.json').exists()
    err = 'Traceback' in log or 'RuntimeError' in log
    if early200 or loss_bad or len(a) > n or done or err or stale:
        print('REPORT_LLAMA',
              f'early200={early200}', f'loss_bad={loss_bad}', f'done={done}', f'err={err}', f'stale={stale}',
              f'recent5={[round(x,4) for x in recent5]}',
              [(r['name'], round(r['balanced_accuracy'], 5), round(r['loss'], 4)) for r in a])
        if len(a) > n:
            flag.write_text(str(len(a)))
        if early200:
            f200.write_text(str(last_step))
check()
`;

try {
  if (!execFileSync(cli, ['status', '-s', s], { encoding: 'utf8', timeout: 8000, stdio: 'pipe' }).includes(instance)) {
    throw new Error('instance mismatch');
  }
  const r = execFileSync(cli, ['ssh', '-s', s, '-i', key, '--', 'python -'], {
    input, encoding: 'utf8', timeout: 20000, stdio: 'pipe',
  });
  if (!r.includes('LLAMA ')) throw new Error('bad output');
  console.log(r.slice(-560));
  console.log('CINDY_PRECHECK_OK');
  process.exit(r.includes('REPORT_LLAMA') ? 0 : 2);
} catch {
  console.log('Check Llama A100 connection');
  process.exit(0);
}
