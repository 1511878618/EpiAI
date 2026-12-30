"""Small real-checkpoint smoke test; run each family in its compatible env.

python scripts/smoke_tsfm.py chronos_21m --output /tmp/chronos-smoke.json
TimeMoE requires the explicit --trust-remote-code flag after code review.
Reads the download helper status file to locate complete local checkpoints.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from EpiAI import config
from EpiAI.models import get


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="+")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    np.random.seed(42)
    torch.manual_seed(42)
    statuses = json.loads((Path(config.DOWNLOAD_DIR) / "tsfm_download_status.json").read_text())
    results = {}
    x = (20 + np.sin(np.arange(24) * 2 * np.pi / 12)).astype(np.float32)
    for name in args.names:
        try:
            model = get(name)(model_path=statuses[name]["path"], local_files_only=True,
                              num_samples=3, batch_size=1,
                              trust_remote_code=args.trust_remote_code)
            pred = model.predict(x, horizon=3)
            assert pred.shape == (1, 3, 1) and np.isfinite(pred).all()
            result = {"shape": list(pred.shape), "prediction": pred.tolist(), "status": "passed"}
            if model.exogenous_supported:
                multi = model.predict(np.stack([x, x * 2], axis=-1), horizon=3,
                                      past_covariates=np.ones((24, 1)),
                                      future_covariates=np.ones((27, 1)))
                assert multi.shape == (1, 3, 2) and np.isfinite(multi).all()
                result["multi_covariate_shape"] = list(multi.shape)
            results[name] = result
        except Exception as exc:
            import traceback
            traceback.print_exc()
            results[name] = {"status": "failed", "error": str(exc)}
        print(name, results[name], flush=True)
        Path(args.output).write_text(json.dumps(results, indent=2))
    return any(r["status"] != "passed" for r in results.values())


if __name__ == "__main__":
    raise SystemExit(main())
