"""One Colab allocation attempt with or without the original L4."""
import os
import subprocess
import sys
from pathlib import Path

cli = Path.home()/'.local/bin/colab'
session = 'ntl-q8-a100'
root = Path(__file__).resolve().parents[1]/'artifacts/qwen8b_depth'


def run(*args):
    return subprocess.run([cli,*args], capture_output=True, text=True, timeout=120,
                          env={**os.environ, 'COLAB_CLI_ASSIGN_RETRIES':'0'})


def check():
    result = run('sessions')
    listing = result.stdout + result.stderr
    if result.returncode or session in listing or 'Hardware: A100' in listing:
        print('Check existing assignments before proceeding')
        return 0
    log = root/'a100_progress.log'
    if '[ntl-q8-depth] gpu-l4-s-ase1b0-sresdrhtjdad' in listing:
        if run('download','-s','ntl-q8-depth','/content/train.log',str(log)).returncode:
            print('Cannot verify L4 progress')
            return 0
    elif 'No active sessions found on server' in listing:
        usage = run('usage')
        if usage.returncode or 'Active assignments: 0' not in usage.stdout + usage.stderr:
            print('Check ambiguous assignment state')
            return 0
        print('No active assignments. Request A100 for restart.')
    else:
        print('Unexpected session list; check before requesting')
        return 0
    progress = log.read_text()
    if (root/'done.json').exists() or any(s in progress for s in ('stage=2 ', 'DONE', 'Traceback', 's1_06250')):
        print('Review training status before further attempts')
        return 0
    if '--check' in sys.argv:
        print('Dry run only. Last recorded:', progress.splitlines()[-1])
        return 2
    result = run('new','-s',session,'--gpu','A100')
    if result.returncode and 'HTTP 503' in result.stdout+result.stderr:
        print('A100 not available')
        return 2
    print('Check A100 allocation', result.returncode)
    return 0


if __name__ == '__main__':
    try:
        code = check()
    except Exception as exc:
        print(type(exc).__name__)
        code = 0
    print('CINDY_PRECHECK_OK')
    sys.exit(code)
