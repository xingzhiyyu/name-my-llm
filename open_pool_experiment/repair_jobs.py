"""Stop only obsolete task-owned workers, then restore deterministic GPU centers."""
from pathlib import Path
import json
import psutil
import numpy as np
from scipy import sparse

root = Path(__file__).resolve().parent
for pid in [14712, 2540, 7728, 31784]:
    if not psutil.pid_exists(pid):
        continue
    process = psutil.Process(pid)
    command = ' '.join(process.cmdline()).lower()
    owned = 'name-llm-open-pool' in command
    # Windows venv launchers retain the script name in their command line.
    if not owned:
        print('Skipping PID with unrelated command', pid, flush=True)
        continue
    process.terminate()
    print('Stopped obsolete experiment PID', pid, flush=True)

from gpu_kmeans import kmeans
for name, k in [('official', 120), ('probe', 30)]:
    x = sparse.load_npz(root / 'cache' / 'dev' / f'{name}.npz')
    np.save(root / 'cache' / 'dev' / f'{name}_centers.npy', kmeans(x, k))
print('Dev centers restored; active full-pool preparation was preserved.', flush=True)
for file in [root / 'cache' / 'dev' / 'expanded_centers.npy',
             root / 'results' / 'development_sweep.csv', root / 'results' / 'selected_configs.json']:
    file.unlink(missing_ok=True)
