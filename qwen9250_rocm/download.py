"""Resume Qwen3-8B downloads from ModelScope. Never execute remote Python."""
import json, os, subprocess
from pathlib import Path
from safetensors import safe_open

root = Path(os.environ["MODEL_DIR"])
root.mkdir(exist_ok=True, parents=True)
url = 'https://modelscope.cn/models/Qwen/Qwen3-8B/resolve/master/'

def fetch(name):
    assert Path(name).name == name and name.endswith(('.json', '.safetensors'))
    path = root/name
    if not path.exists():
        part = root/(name+'.part')
        subprocess.run(['curl','-fL','--retry','6','--retry-all-errors','--connect-timeout','30',
                        '-C','-','-o',str(part),url+name],check=True)
        if name.endswith('.json'):
            json.loads(part.read_text())
        else:
            with safe_open(part,framework='pt') as f:
                assert f.keys()
        part.replace(path)
    return path

for name in ['config.json','tokenizer_config.json','tokenizer.json']:
    fetch(name)
index = json.loads(fetch('model.safetensors.index.json').read_text())
for shard in sorted(set(index['weight_map'].values())):
    print(shard,flush=True)
    fetch(shard)
