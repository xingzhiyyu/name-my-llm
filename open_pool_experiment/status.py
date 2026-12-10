import json
from pathlib import Path
import sys
import psutil

root = Path(__file__).resolve().parent
for name in sys.argv[1:]:
    receipt = json.loads((root / 'logs' / f'{name}_receipt.json').read_text())
    print(json.dumps({'job': name, 'running': psutil.pid_exists(receipt['pid']), 'pid': receipt['pid'],
                      'available_ram_gb': round(psutil.virtual_memory().available / 1e9, 2)}))
    if psutil.pid_exists(receipt['pid']):
        process = psutil.Process(receipt['pid'])
        print(json.dumps({'cpu_seconds': sum(process.cpu_times()[:2]), 'rss_mb': process.memory_info().rss / 1e6,
                          'threads': process.num_threads()}))
        for child in process.children(recursive=True):
            print(json.dumps({'child_pid': child.pid, 'name': child.name(), 'cpu_seconds': sum(child.cpu_times()[:2]),
                              'rss_mb': child.memory_info().rss / 1e6, 'threads': child.num_threads()}))
    for stage in ['dev', 'final']:
        folder = root / 'cache' / stage
        if folder.exists():
            print(stage, 'cache files:', len(list(folder.iterdir())), 'ready:', (folder / 'ready.json').exists())
    print('\n'.join((root / 'logs' / f'{name}.log').read_text(encoding='utf-8', errors='replace').splitlines()[-15:]))
