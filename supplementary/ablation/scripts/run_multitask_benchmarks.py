#!/usr/bin/env python3
"""
Run multi-task benchmarks similar to run_dataset_benchmarks.py
但使用 multi-task learning approach
"""

import argparse
import subprocess
import yaml
from pathlib import Path
import shutil
from datetime import datetime


def run_multitask_training(config_path: Path, output_name: str, torch_home: str):
    """Run single multi-task training"""

    env = {
        'TORCH_HOME': torch_home,
        'PYTHONUNBUFFERED': '1',
    }

    cmd = [
        'python3', '-m', 'src.train_multitask',
        '--config', str(config_path),
    ]

    print(f"\n{'='*80}")
    print(f"Training: {output_name}")
    print(f"Config: {config_path}")
    print(f"{'='*80}")

    result = subprocess.run(cmd, env=env)

    if result.returncode != 0:
        print(f"❌ Training failed for {output_name}")
        return False
    else:
        print(f"✓ Training completed for {output_name}")
        return True


def main():
    parser = argparse.ArgumentParser(
        description='Run multi-task benchmarks on clean dataset with extracted masks'
    )
    parser.add_argument(
        '--mode',
        choices=['baseline', 'extended', 'all'],
        default='baseline',
        help='Which benchmarks to run'
    )
    parser.add_argument(
        '--torch_home',
        default='$TORCH_HOME',
        help='TORCH_HOME directory'
    )
    parser.add_argument(
        '--output_dir',
        default='outputs',
        help='Output directory'
    )

    args = parser.parse_args()

    # Configs to run
    baseline_configs = [
        'configs/multitask_resnet18.yaml',
        'configs/multitask_resnet34.yaml',
        'configs/multitask_resnet50.yaml',
        'configs/multitask_efficientnet_b0.yaml',
    ]

    extended_configs = [
        'configs/multitask_resnet18_aug.yaml',
        'configs/multitask_resnet50_aug.yaml',
        'configs/multitask_efficientnet_b0_aug.yaml',
        'configs/multitask_resnet18_focal.yaml',
        'configs/multitask_resnet50_focal.yaml',
    ]

    # Select configs
    if args.mode == 'baseline':
        configs = baseline_configs
    elif args.mode == 'extended':
        configs = baseline_configs + extended_configs
    else:  # all
        configs = baseline_configs + extended_configs

    print(f"{'='*80}")
    print(f"Multi-Task Benchmark Training")
    print(f"{'='*80}")
    print(f"Mode: {args.mode}")
    print(f"Configs to run: {len(configs)}")
    print(f"Output: {args.output_dir}")
    print(f"TORCH_HOME: {args.torch_home}")
    print(f"{'='*80}")

    # Run trainings
    results = []
    for i, config_path in enumerate(configs, 1):
        config_path = Path(config_path)

        if not config_path.exists():
            print(f"⚠️  Config not found: {config_path}")
            continue

        output_name = config_path.stem

        print(f"\n{'='*80}")
        print(f"[{i}/{len(configs)}] {output_name}")
        print(f"{'='*80}")

        success = run_multitask_training(
            config_path=config_path,
            output_name=output_name,
            torch_home=args.torch_home,
        )

        results.append({
            'config': str(config_path),
            'name': output_name,
            'success': success,
        })

    # Summary
    print(f"\n{'='*80}")
    print(f"SUMMARY")
    print(f"{'='*80}")

    successful = sum(1 for r in results if r['success'])
    failed = len(results) - successful

    print(f"Total: {len(results)}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")

    if failed > 0:
        print("\nFailed trainings:")
        for r in results:
            if not r['success']:
                print(f"  - {r['name']}")

    print(f"\n✓ Multi-task benchmarks complete!")
    print(f"  Results in: {args.output_dir}/")

    # Summarize
    print(f"\nGenerating summary CSV...")
    subprocess.run([
        'python3', 'scripts/summarize_runs.py',
        '--outputs', args.output_dir,
        '--out', f"{args.output_dir}/summary_multitask_{args.mode}.csv"
    ])

    print(f"✓ Summary: {args.output_dir}/summary_multitask_{args.mode}.csv")


if __name__ == '__main__':
    main()
