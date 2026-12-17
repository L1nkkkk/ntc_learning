"""Fetch only the pinned Khronos Sponza sample. Python 3.9+, no packages."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import time
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT.parent / 'runs/exp025/assets'
REV = '6927e3f720516e33929f0361d564a2c075f4b3d2'
BASE = 'https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/{}/Models/Sponza/glTF/'


def fetch(row):
    name, size, sha = row
    if Path(name).name != name or not name.endswith(('.jpg', '.png', '.bin', '.gltf')):
        raise ValueError(name)
    path = ASSETS / name

    def valid(data):
        return len(data) == size and hashlib.sha256(data).hexdigest() == sha

    if path.is_file() and valid(path.read_bytes()):
        return name
    if path.exists():
        raise ValueError(f"File {path} differs from the pinned asset. Move it aside before retrying.")
    for ref in (REV, 'main', REV):
        try:
            with urlopen(BASE.format(ref) + name, timeout=40) as stream:
                data = stream.read(size + 1)
            if not valid(data):
                raise ValueError(f"Length or SHA-256 mismatch for {name}")
            tmp = path.with_suffix(path.suffix + '.part')
            tmp.write_bytes(data)
            tmp.replace(path)
            return name
        except (URLError, OSError, ValueError) as exc:
            cause = exc
            time.sleep(0.6)
    raise RuntimeError(f"{name}: {cause}")


def prepare():
    ASSETS.mkdir(exist_ok=True)
    (ASSETS / '.gdignore').touch()
    files = json.loads((ROOT / 'assets.json').read_text('utf-8'))
    print('Khronos glTF Sample Assets / Sponza (Crytek). See README.md for terms.', flush=True)
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        tasks = [pool.submit(fetch, row) for row in files]
        for n, task in enumerate(concurrent.futures.as_completed(tasks), 1):
            print(f'[{n}/{len(tasks)}] {task.result()} OK', flush=True)
    print('Verified 71 Sponza source files.')
