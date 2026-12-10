"""Wait for bounded-memory preparation/selection, then run full remote training."""
from pathlib import Path
import subprocess
import sys
import time

root = Path(__file__).resolve().parent
required = [root/'cache'/'final'/'ready.json', root/'results'/'selected_configs.json']
while not all(path.exists() for path in required):
    print('Waiting for:', [str(path.relative_to(root)) for path in required if not path.exists()], flush=True)
    time.sleep(20)
for script in ['gpu_linear.py', 'analyze_remote.py']:
    result = subprocess.run([sys.executable, '-u', str(root/script)], cwd=root)
    if result.returncode:
        raise SystemExit(result.returncode)
print('REMOTE TRAINING AND ANALYSIS COMPLETE', flush=True)
