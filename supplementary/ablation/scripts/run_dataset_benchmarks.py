from __future__ import annotations

import argparse
import os
import re
import subprocess
from pathlib import Path

import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run benchmarks on a different dataset_dir")
    parser.add_argument("--dataset_dir", type=str, required=True)
    parser.add_argument("--mode", type=str, default="extended", choices=["baseline", "extended", "custom"])
    parser.add_argument("--configs", nargs="*", default=None, help="Config filenames for custom mode")
    parser.add_argument("--train_csv", type=str, default=None)
    parser.add_argument("--test_csv", type=str, default=None)
    parser.add_argument("--torch_home", type=str, default=None, help="TORCH_HOME for cached weights")
    parser.add_argument("--continue_on_fail", action="store_true", help="Continue to next config on error")
    return parser.parse_args()


def load_config_list(mode: str, root: Path, custom: list[str] | None) -> list[Path]:
    if mode == "baseline":
        return [root / "configs" / "baseline_overall.yaml"]
    if mode == "custom":
        if not custom:
            raise ValueError("custom mode requires --configs")
        return [root / "configs" / c for c in custom]

    # extended: parse scripts/run_benchmarks_extended.sh
    script_path = root / "scripts" / "run_benchmarks_extended.sh"
    text = script_path.read_text()
    names = re.findall(r"benchmark_[^\s]+\.yaml", text)
    return [root / "configs" / name for name in names]


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    config_paths = load_config_list(args.mode, root, args.configs)

    out_dir = root / "outputs" / "tmp_configs" / args.dataset_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    torch_home = (
        args.torch_home
        or os.environ.get("TORCH_HOME")
        or "$TORCH_HOME"
    )
    env = os.environ.copy()
    env["TORCH_HOME"] = torch_home
    print(f"Using TORCH_HOME={torch_home}")

    for cfg_path in config_paths:
        cfg = yaml.safe_load(cfg_path.read_text())
        cfg.setdefault("data", {})["dataset_dir"] = args.dataset_dir
        if args.train_csv:
            cfg["data"]["train_csv"] = args.train_csv
        if args.test_csv:
            cfg["data"]["test_csv"] = args.test_csv

        run_name = cfg.get("run_name", cfg_path.stem)
        cfg["run_name"] = f"{run_name}_{args.dataset_dir}"

        out_cfg = out_dir / cfg_path.name
        out_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False))

        cmd = ["python3", "-m", "src.train", "--config", str(out_cfg)]
        print("==> Running", out_cfg)
        if args.continue_on_fail:
            try:
                subprocess.run(cmd, check=True, env=env)
            except subprocess.CalledProcessError as exc:
                print(f"WARNING: {out_cfg} failed with {exc}. Continuing.")
        else:
            subprocess.run(cmd, check=True, env=env)


if __name__ == "__main__":
    main()
