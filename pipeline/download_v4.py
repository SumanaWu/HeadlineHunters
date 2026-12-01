"""Download the current v4 dataset and verify against the committed manifest."""
import hashlib
import json
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[1]
BASE = 'https://huggingface.co/datasets/SumanaWu/headlinehunters-cis5190-news-source-fall2026/resolve/main/'

def main():
    folder = ROOT / 'data/v4'
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    for name, expected in manifest['files'].items():
        path = folder / name
        if path.exists():
            with path.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() == expected:
                    print('Verified', path, flush=True)
                    continue
            raise ValueError(f'Existing file has unexpected checksum; preserve or move it before retrying: {path}')
        temporary = path.with_suffix(path.suffix + '.tmp')
        with requests.get(BASE + name, stream=True, timeout=120) as response:
            response.raise_for_status()
            with temporary.open('wb') as output:
                for chunk in response.iter_content(1024 * 1024):
                    if chunk:
                        output.write(chunk)
        with temporary.open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        if actual != expected:
            raise ValueError(f'Checksum mismatch for {name}; the remote dataset may have changed')
        temporary.replace(path)
        print('Downloaded and verified', path, flush=True)

if __name__ == '__main__':
    main()
