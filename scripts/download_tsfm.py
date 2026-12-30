"""Download all paper TSFM checkpoints, continuing after individual failures.

Run: python -u scripts/download_tsfm.py
Logs and a resumable status JSON live under EpiAI.config.DOWNLOAD_DIR.
No checkpoint code is executed and no inference dependencies are required.
"""
import json
import os
from pathlib import Path
import time

os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")

from EpiAI import config
from EpiAI.models import get
from EpiAI.models.tsfm import VARIANTS


def main():
    root = Path(config.DOWNLOAD_DIR).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    status_file = root / "tsfm_download_status.json"
    status = {}
    for name in VARIANTS:
        model = get(name)()
        print(f"START {name} {model.model_id}", flush=True)
        for attempt in range(1, 4):
            try:
                path = model.download()
                files = [p for p in path.rglob("*")
                         if p.is_file() and ".cache" not in p.relative_to(path).parts]
                status[name] = {"status": "downloaded", "path": str(path),
                                "files": len(files), "bytes": sum(p.stat().st_size for p in files),
                                "repo_id": model.model_id, "revision": model.revision}
                print(f"DONE {name} {status[name]}", flush=True)
                break
            except Exception as exc:
                status[name] = {"status": "failed", "error": str(exc), "attempt": attempt}
                print(f"ERROR {name} attempt={attempt}: {exc}", flush=True)
                if attempt < 3:
                    time.sleep(5 * attempt)
            finally:
                tmp = status_file.with_suffix(".tmp")
                tmp.write_text(json.dumps(status, indent=2, ensure_ascii=False))
                tmp.replace(status_file)
    failed = [name for name, item in status.items() if item["status"] != "downloaded"]
    print(f"FINISHED total={len(status)} failed={failed}", flush=True)
    return bool(failed)


if __name__ == "__main__":
    raise SystemExit(main())
