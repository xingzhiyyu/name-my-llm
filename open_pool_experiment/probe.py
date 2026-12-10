import importlib.metadata
import json
import os
import platform
import shutil
import sys
from pathlib import Path

report = {'host': platform.node(), 'python': sys.executable, 'cwd': os.getcwd(),
          'cpu_count': os.cpu_count(), 'packages': {}}
for name in ['numpy', 'pandas', 'scipy', 'scikit-learn', 'torch', 'pyarrow', 'matplotlib', 'psutil']:
    try:
        report['packages'][name] = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        report['packages'][name] = None
try:
    import psutil
    report['memory'] = psutil.virtual_memory()._asdict()
except ImportError:
    pass
try:
    import torch
    report['cuda_available'] = torch.cuda.is_available()
    if report['cuda_available']:
        report['gpu'] = torch.cuda.get_device_name(0)
except ImportError:
    pass
report['disk'] = shutil.disk_usage(Path(__file__).anchor)._asdict()
print(json.dumps(report, indent=2))
