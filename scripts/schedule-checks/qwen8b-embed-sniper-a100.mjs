import { execFileSync } from 'node:child_process';
import { homedir } from 'node:os';
import { join } from 'node:path';

const cli = join(homedir(), '.local/bin/colab');
const session = 'ntl-q8embed-a100';
const env = { ...process.env, COLAB_CLI_ASSIGN_RETRIES: '0' };

function isTransient(text) {
  return /SSLError|SSLEOFError|ConnectionError|ConnectionReset|ReadTimeout|ConnectTimeout|MaxRetryError|HTTP 503|HTTP 502|HTTP 504/i.test(text);
}

function run(args, timeout = 65000) {
  try {
    const out = execFileSync(cli, args, { encoding: 'utf8', timeout, stdio: 'pipe', env });
    return { code: 0, text: out };
  } catch (err) {
    const out = `${err.stdout || ''}${err.stderr || ''}`;
    return { code: typeof err.status === 'number' ? err.status : 1, text: out };
  }
}

const sess = run(['sessions'], 20000);
if (sess.code !== 0) {
  if (isTransient(sess.text)) {
    console.log('TRANSIENT_SESSIONS_ERR');
    process.exit(2);
  }
  console.log('COLAB_SESSIONS_ERR:', sess.text.slice(-300));
  process.exit(0);
}
if (sess.text.includes(session) || sess.text.includes('Hardware: A100')) {
  console.log('A100_ALREADY_ACTIVE:', sess.text.trim());
  console.log('CINDY_PRECHECK_OK');
  process.exit(0);
}

const alloc = run(['new', '-s', session, '--gpu', 'A100'], 65000);
if (alloc.code === 0) {
  console.log('A100_ALLOCATED:', alloc.text.trim());
  console.log('CINDY_PRECHECK_OK');
  process.exit(0);
}
if (alloc.text.includes('HTTP 503')) {
  console.log('A100_503_UNAVAILABLE');
  console.log('CINDY_PRECHECK_OK');
  process.exit(2);
}
if (isTransient(alloc.text)) {
  console.log('TRANSIENT_ALLOC_ERR');
  process.exit(2);
}

console.log('A100_ALLOC_UNEXPECTED:', alloc.text.slice(-400));
process.exit(0);
