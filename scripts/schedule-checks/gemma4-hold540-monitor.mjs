import { execFileSync } from 'node:child_process';
import fs from 'node:fs';

const COLAB = '/Users/xingzhiyu/.local/bin/colab';
const SESSION = 'gemma4-hold540';
const SSH_KEY = '/tmp/gemma4_qlora_colab_key';
const STATE_FILE = '/tmp/cindy_gemma4_hold540_seen.json';

function runCmd(cmd, args, timeoutMs = 25000) {
  return execFileSync(cmd, args, {
    encoding: 'utf8',
    timeout: timeoutMs,
    stdio: ['ignore', 'pipe', 'pipe'],
  });
}

// 1. Always check colab status first so we never recreate a disappeared VM via ssh.
let statusOut = '';
try {
  statusOut = runCmd(COLAB, ['status', '-s', SESSION], 20000);
} catch (err) {
  const combined = `${err.stdout || ''}\n${err.stderr || ''}\n${err.message || ''}`;
  if (/not found|no active|no session|does not exist|stopped|not running/i.test(combined)) {
    console.log('RUNTIME_MISSING: colab status indicates gemma4-hold540 is gone.');
    console.log('CINDY_PRECHECK_OK');
    process.exit(0);
  }
  console.error(`TRANSIENT_STATUS_ERROR: ${combined.trim()}`);
  process.exit(1);
}

if (!/gpu-l4-|gemma4-hold540/i.test(statusOut)) {
  console.log(`RUNTIME_MISSING_OUTPUT: ${statusOut.trim()}`);
  console.log('CINDY_PRECHECK_OK');
  process.exit(0);
}

// 2. Inspect PID 5225 and /content/hold540.log.
let sshOut = '';
try {
  sshOut = runCmd(
    COLAB,
    [
      'ssh', '-s', SESSION, '-i', SSH_KEY, '--force', '--',
      "ps -p 5225 -o pid= || true; echo '===HOLD540_LOG==='; cat /content/hold540.log 2>/dev/null || true",
    ],
    30000
  );
} catch (err) {
  const combined = `${err.stdout || ''}\n${err.stderr || ''}\n${err.message || ''}`;
  console.error(`TRANSIENT_SSH_ERROR: ${combined.trim()}`);
  process.exit(1);
}

const marker = '===HOLD540_LOG===';
const idx = sshOut.indexOf(marker);
if (idx === -1) {
  console.error('INCOMPLETE_SSH_OUTPUT');
  process.exit(1);
}

const pidPart = sshOut.slice(0, idx);
const logText = sshOut.slice(idx + marker.length);
const pidAlive = /\b5225\b/.test(pidPart);
const done = logText.includes('HOLD540_DONE');
const hasError = /Traceback \(most recent call last\)|OutOfMemoryError|CUDA out of memory|RuntimeError:/i.test(logText);

// Check sustained loss collapse (>2.5 for last 3 logged steps)
const lossMatches = [...logText.matchAll(/'loss':\s*'([0-9.eE+-]+)'/g)].map(m => Number(m[1]));
const last3 = lossMatches.slice(-3);
const lossCollapse = last3.length === 3 && last3.every(v => !Number.isFinite(v) || v > 2.5);

let state = { reportedExports: [] };
try {
  if (fs.existsSync(STATE_FILE)) {
    state = JSON.parse(fs.readFileSync(STATE_FILE, 'utf8'));
    if (!Array.isArray(state.reportedExports)) state.reportedExports = [];
  }
} catch {
  state = { reportedExports: [] };
}

const foundExports = ['e1', 'e2', 'e3'].filter(tag => logText.includes(`EXPORTED [${tag}]:`));
const newExports = foundExports.filter(tag => !state.reportedExports.includes(tag));

if (done || hasError || !pidAlive || lossCollapse) {
  console.log(
    JSON.stringify({
      trigger: 'terminal_or_alert',
      pidAlive,
      done,
      hasError,
      lossCollapse,
      foundExports,
      lastLosses: last3,
    })
  );
  console.log('CINDY_PRECHECK_OK');
  process.exit(0);
}

if (newExports.length > 0) {
  state.reportedExports = [...new Set([...state.reportedExports, ...newExports])];
  fs.writeFileSync(STATE_FILE, JSON.stringify(state, null, 2));
  console.log(
    JSON.stringify({
      trigger: 'new_epoch_export',
      newExports,
      foundExports,
      lastLosses: last3,
    })
  );
  console.log('CINDY_PRECHECK_OK');
  process.exit(0);
}

console.log(
  JSON.stringify({
    status: 'running_idle_skip',
    pidAlive,
    foundExports,
    stepsLogged: lossMatches.length,
    lastLoss: lossMatches.length ? lossMatches[lossMatches.length - 1] : null,
  })
);
console.log('CINDY_PRECHECK_OK');
process.exit(2);
