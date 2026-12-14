"""Resume the official Gemma 4 12B weights from ModelScope."""
import os
import subprocess
from pathlib import Path

ROOT = Path("model")
BASE = "https://modelscope.cn/models/Google/gemma-4-12B/resolve/master"
FILES = ["config.json", "tokenizer_config.json", "tokenizer.json", "model.safetensors"]
WEIGHT_BYTES = 23919549408


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        dest = ROOT / name
        if dest.exists() and (name != "model.safetensors" or dest.stat().st_size == WEIGHT_BYTES):
            print(f"Already present: {name} ({dest.stat().st_size} bytes)", flush=True)
            continue
        part = dest.with_suffix(dest.suffix + ".part")
        url = f"{BASE}/{name}"
        command = ["curl", "--fail", "--location", "--retry", "6", "--retry-all-errors",
                   "--connect-timeout", "20", "--continue-at", "-", "--output", str(part), url]
        print(f"Downloading {name}", flush=True)
        subprocess.run(command, check=True)
        if name == "model.safetensors" and part.stat().st_size != WEIGHT_BYTES:
            raise RuntimeError(f"Unexpected model file size: {part.stat().st_size}")
        os.replace(part, dest)
        print(f"Ready: {name} ({dest.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
