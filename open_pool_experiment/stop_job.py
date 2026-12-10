"""Stop one explicitly named task-owned job, never unrelated remote work."""
import json
from pathlib import Path
import sys
import psutil

root = Path(__file__).resolve().parent
receipt = json.loads((root/'logs'/f'{sys.argv[1]}_receipt.json').read_text())
pid = receipt['pid']
if psutil.pid_exists(pid):
    parent = psutil.Process(pid)
    if 'name-llm-open-pool' not in ' '.join(parent.cmdline()).lower():
        raise RuntimeError('PID no longer belongs to the experiment; refusing to stop')
    for child in reversed(parent.children(recursive=True)):
        child.terminate()
    parent.terminate()
    print('Stopped task-owned job', sys.argv[1], pid)
