"""Task-scoped SSH transport to the user-selected Windows compute host."""
import argparse
import os
import subprocess
from pathlib import Path

HOST = '13581@192.168.5.2'
KEY = str(Path('~/.ssh/gpu_remote_key').expanduser())
ROOT = 'D:/name-llm-open-pool'
PYTHON = 'D:\\dl-env\\Scripts\\python.exe'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['upload', 'download', 'run'])
    parser.add_argument('paths', nargs='+')
    args = parser.parse_args()
    if args.action == 'upload':
        cmd = ['scp', '-i', KEY, '-o', 'BatchMode=yes', *args.paths, f'{HOST}:{ROOT}/']
    elif args.action == 'download':
        cmd = ['scp', '-i', KEY, '-o', 'BatchMode=yes', '-r', f'{HOST}:{ROOT}/{args.paths[0]}', args.paths[1]]
    else:
        command = f'cmd /c "cd /d D:\\name-llm-open-pool && {PYTHON} -u ' + ' '.join(args.paths) + '"'
        cmd = ['ssh', '-i', KEY, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
               '-o', 'ServerAliveInterval=30', '-o', 'ServerAliveCountMax=6', HOST, command]
    result = subprocess.run(cmd)
    raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
