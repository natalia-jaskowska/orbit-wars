#!/usr/bin/env python3
"""Package a dual-format (2p + 4p) OrbitNet Kaggle Simulations submission bundle (``submission.tar.gz``).

Assembles:
- ``main.py`` (from ``orbit_wars.deploy.submission_main``)
- ``orbit_wars/`` package source
- ``deploy.json`` (2p/4p checkpoint paths, thread count, and ``size_bias`` calibration)
- ``model_2p.pt`` and ``model_4p.pt`` (optionally baking ``count_bias`` on the fly)
- Optional vendored ``deps-cp311.tar.xz`` (NumPy-2-compatible ``numba``/``llvmlite`` wheels
  required by Kaggle's offline Python 3.11 Simulations runtime)
"""

from __future__ import annotations

import argparse
import json
import shutil
import tarfile
import tempfile
import zipfile
from pathlib import Path

from orbit_wars.training.calibration import bake_count_bias


def package_submission(
    ckpt_2p: Path,
    ckpt_4p: Path,
    output: Path,
    *,
    count_bias_2p: float = 0.0,
    size_bias_2p: float = -1.01,
    count_bias_4p: float = 0.0,
    size_bias_4p: float = -1.33,
    torch_threads: int = 2,
    wheels_dir: Path | None = None,
) -> Path:
    pkg_root = Path(__file__).resolve().parents[1] / "src" / "orbit_wars"
    with tempfile.TemporaryDirectory() as tmp:
        bundle = Path(tmp) / "bundle"
        bundle.mkdir()

        shutil.copytree(
            pkg_root,
            bundle / "orbit_wars",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        shutil.copy2(pkg_root / "deploy" / "submission_main.py", bundle / "main.py")

        dst_2p = bundle / "model_2p.pt"
        dst_4p = bundle / "model_4p.pt"
        if count_bias_2p:
            bake_count_bias(ckpt_2p, dst_2p, count_bias_2p)
        else:
            shutil.copy2(ckpt_2p, dst_2p)
        if count_bias_4p:
            bake_count_bias(ckpt_4p, dst_4p, count_bias_4p)
        else:
            shutil.copy2(ckpt_4p, dst_4p)

        deploy_cfg = {
            "torch_threads": int(torch_threads),
            "profile_timing": False,
            "agent_2p": {"checkpoint": "model_2p.pt", "size_bias": float(size_bias_2p)},
            "agent_4p": {"checkpoint": "model_4p.pt", "size_bias": float(size_bias_4p)},
        }
        (bundle / "deploy.json").write_text(json.dumps(deploy_cfg, indent=2) + "\n", encoding="utf-8")

        if wheels_dir is not None:
            deps_tmp = Path(tmp) / "deps_unpacked"
            deps_tmp.mkdir()
            for whl in sorted(wheels_dir.glob("*.whl")):
                with zipfile.ZipFile(whl) as zf:
                    zf.extractall(deps_tmp)
            with tarfile.open(bundle / "deps-cp311.tar.xz", "w:xz") as xz:
                for item in sorted(deps_tmp.iterdir()):
                    xz.add(item, arcname=item.name)

        output.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(output, "w:gz") as tar:
            for item in sorted(bundle.iterdir()):
                tar.add(item, arcname=item.name)
    return output


def main() -> None:
    ap = argparse.ArgumentParser(description="Package a 2p+4p OrbitNet submission.tar.gz bundle.")
    ap.add_argument("--ckpt-2p", type=Path, required=True)
    ap.add_argument("--ckpt-4p", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("submission.tar.gz"))
    ap.add_argument("--count-bias-2p", type=float, default=1.73, help="Set 0 if already baked.")
    ap.add_argument("--size-bias-2p", type=float, default=-1.01)
    ap.add_argument("--count-bias-4p", type=float, default=0.68, help="Set 0 if already baked.")
    ap.add_argument("--size-bias-4p", type=float, default=-1.33)
    ap.add_argument("--torch-threads", type=int, default=2)
    ap.add_argument("--wheels-dir", type=Path, default=None, help="Optional dir with cp311 numba/llvmlite wheels.")
    args = ap.parse_args()

    out = package_submission(
        args.ckpt_2p,
        args.ckpt_4p,
        args.out,
        count_bias_2p=args.count_bias_2p,
        size_bias_2p=args.size_bias_2p,
        count_bias_4p=args.count_bias_4p,
        size_bias_4p=args.size_bias_4p,
        torch_threads=args.torch_threads,
        wheels_dir=args.wheels_dir,
    )
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
