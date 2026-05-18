#!/usr/bin/env python3
"""Post-training diagnosis CLI for gradient and parameter norms.

Reads logged data from WandB or local CSV and generates a diagnosis report.
Supports efficient sampling to avoid loading all data.

Usage:
    # From local CSV:
    python3 diagnose_run.py --source local --log-dir ./gradient_logs/

    # From WandB:
    python3 diagnose_run.py --source wandb --entity luyu123_hust --project myproject --run abc123

    # Efficient sampling:
    python3 diagnose_run.py --source local --log-dir ./gradient_logs/ --sample-rate 10
    python3 diagnose_run.py --source local --log-dir ./gradient_logs/ --epochs 1,5,10,15,20

    # With role map:
    python3 diagnose_run.py --source local --log-dir ./gradient_logs/ --role-map role_map.json
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

# Proxy for WandB access behind GFW
import os
os.environ.setdefault("HTTP_PROXY", "http://127.0.0.1:7890")
os.environ.setdefault("HTTPS_PROXY", "http://127.0.0.1:7890")
os.environ.setdefault("ALL_PROXY", "http://127.0.0.1:7890")


def load_local_csv(log_dir, sample_rate=1, epochs=None):
    """Load gradient and parameter data from local CSV files.

    Args:
        log_dir: Path to gradient_logs directory.
        sample_rate: Only load every N-th row.
        epochs: If set, only load data from these epochs.

    Returns:
        (grad_data, param_data, metadata) where data is dict of module_name -> list of records.
    """
    log_dir = Path(log_dir)

    # Load metadata
    meta_path = log_dir / "metadata.json"
    metadata = {}
    if meta_path.exists():
        with open(meta_path) as f:
            metadata = json.load(f)

    # Load gradient norms
    grad_data = defaultdict(list)
    grad_path = log_dir / "grad_norms.csv"
    if grad_path.exists():
        with open(grad_path) as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader):
                if i % sample_rate != 0:
                    continue
                epoch = int(row["epoch"])
                if epochs and epoch not in epochs:
                    continue
                grad_data[row["module_name"]].append({
                    "step": int(row["step"]),
                    "epoch": epoch,
                    "role": row["role"],
                    "grad_norm": float(row["grad_norm"]),
                })

    # Load parameter norms
    param_data = defaultdict(list)
    param_path = log_dir / "param_norms.csv"
    if param_path.exists():
        with open(param_path) as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader):
                if i % sample_rate != 0:
                    continue
                epoch = int(row["epoch"])
                if epochs and epoch not in epochs:
                    continue
                param_data[row["module_name"]].append({
                    "step": int(row["step"]),
                    "epoch": epoch,
                    "role": row["role"],
                    "param_l1": float(row["param_l1"]),
                    "param_l2": float(row["param_l2"]),
                })

    return grad_data, param_data, metadata


def load_wandb_data(entity, project, run_id, sample_rate=1, epochs=None):
    """Load gradient and parameter data from WandB.

    Args:
        entity: WandB entity (username/team).
        project: WandB project name.
        run_id: WandB run ID.
        sample_rate: Only load every N-th logged step.
        epochs: If set, only load data from these epochs.

    Returns:
        (grad_data, param_data, metadata)
    """
    import wandb
    api = wandb.Api()
    run = api.run(f"{entity}/{project}/{run_id}")

    # Get all metric keys
    grad_keys = []
    param_keys = []
    for key in run.history(stream="keys"):
        if key.startswith("grad_norm/"):
            grad_keys.append(key)
        elif key.startswith("param_l1/") or key.startswith("param_l2/"):
            param_keys.append(key)

    # Scan history
    grad_data = defaultdict(list)
    param_data = defaultdict(list)

    all_keys = grad_keys + param_keys + ["monitor/step", "monitor/epoch"]
    for i, row in enumerate(run.scan_history(keys=all_keys)):
        if i % sample_rate != 0:
            continue

        step = row.get("monitor/step", i)
        epoch = row.get("monitor/epoch", 0)

        if epochs and epoch not in epochs:
            continue

        for key in grad_keys:
            module_name = key.replace("grad_norm/", "")
            if key in row and row[key] is not None:
                grad_data[module_name].append({
                    "step": step, "epoch": epoch,
                    "role": "unknown",  # WandB doesn't store role in history
                    "grad_norm": row[key],
                })

        for key in param_keys:
            if key.startswith("param_l1/"):
                module_name = key.replace("param_l1/", "")
                l2_key = f"param_l2/{module_name}"
                if key in row and row[key] is not None:
                    param_data[module_name].append({
                        "step": step, "epoch": epoch,
                        "role": "unknown",
                        "param_l1": row[key],
                        "param_l2": row.get(l2_key, 0.0),
                    })

    return grad_data, param_data, {}


def compute_stats(records, value_key):
    """Compute statistics for a list of records."""
    values = [r[value_key] for r in records]
    if not values:
        return None
    mean = sum(values) / len(values)
    std = (sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5
    return {
        "mean": mean, "std": std,
        "min": min(values), "max": max(values),
        "count": len(values),
    }


def diagnose(grad_data, param_data, metadata, grad_threshold=(1e-7, 1e3)):
    """Run architecture-aware diagnosis.

    Returns:
        dict with flags, recommendations, and statistics.
    """
    module_roles = metadata.get("module_roles", {})
    if not module_roles:
        # Try to infer roles from data
        for name, records in grad_data.items():
            if records:
                module_roles[name] = records[0].get("role", "unknown")

    flags = []
    recommendations = []
    grad_stats = {}
    param_stats = {}

    # Analyze gradient norms
    for name, records in grad_data.items():
        stats = compute_stats(records, "grad_norm")
        if not stats:
            continue
        stats["role"] = module_roles.get(name, "unknown")
        grad_stats[name] = stats

        # Vanishing
        if stats["mean"] < grad_threshold[0]:
            flags.append({
                "module": name, "role": stats["role"],
                "type": "vanishing", "severity": "high",
                "detail": f"Mean grad norm {stats['mean']:.2e} < threshold {grad_threshold[0]:.2e}",
            })

        # Exploding
        if stats["max"] > grad_threshold[1]:
            flags.append({
                "module": name, "role": stats["role"],
                "type": "exploding", "severity": "high",
                "detail": f"Max grad norm {stats['max']:.2e} > threshold {grad_threshold[1]:.2e}",
            })

        # Unstable
        if stats["mean"] > 0 and stats["std"] / stats["mean"] > 10:
            flags.append({
                "module": name, "role": stats["role"],
                "type": "unstable", "severity": "medium",
                "detail": f"Grad std/mean = {stats['std'] / stats['mean']:.1f}x",
            })

    # Analyze parameter norms
    for name, records in param_data.items():
        stats = compute_stats(records, "param_l2")
        if not stats:
            continue
        stats["role"] = module_roles.get(name, "unknown")
        param_stats[name] = stats

        # Dead module
        if len(records) > 5:
            l2_values = [r["param_l2"] for r in records]
            variation = max(l2_values) - min(l2_values)
            if stats["mean"] > 0 and variation / stats["mean"] < 1e-6:
                flags.append({
                    "module": name, "role": stats["role"],
                    "type": "dead_module", "severity": "high",
                    "detail": f"Param norm unchanged (variation {variation:.2e})",
                })

    # Cross-module: branch imbalance
    role_groups = defaultdict(list)
    for name, stats in grad_stats.items():
        role_groups[stats["role"]].append((name, stats))

    for role, members in role_groups.items():
        if len(members) < 2:
            continue
        means = [(name, s["mean"]) for name, s in members if s["mean"] > 0]
        if len(means) < 2:
            continue
        means.sort(key=lambda x: x[1])
        weakest, weakest_norm = means[0]
        strongest, strongest_norm = means[-1]
        if strongest_norm / max(weakest_norm, 1e-12) > 100:
            flags.append({
                "module": weakest, "role": role,
                "type": "branch_imbalance", "severity": "medium",
                "detail": f"Grad norm {weakest_norm:.2e} is {strongest_norm / max(weakest_norm, 1e-12):.0f}x smaller than {strongest}",
            })

    # Recommendations
    for flag in flags:
        if flag["type"] == "vanishing":
            recommendations.append(
                f"[{flag['module']}] ({flag['role']}): 梯度消失 — 检查损失是否流经此模块, "
                f"考虑使用残差连接或调整初始化"
            )
        elif flag["type"] == "exploding":
            recommendations.append(
                f"[{flag['module']}] ({flag['role']}): 梯度爆炸 — 添加 gradient clipping "
                f"(torch.nn.utils.clip_grad_norm_ max_norm=1.0)"
            )
        elif flag["type"] == "branch_imbalance":
            recommendations.append(
                f"[{flag['module']}] ({flag['role']}): 分支不平衡 — 此模块的梯度远小于同角色的其他模块, "
                f"检查该分支是否被损失函数有效驱动"
            )
        elif flag["type"] == "dead_module":
            recommendations.append(
                f"[{flag['module']}] ({flag['role']}): 参数无变化 — 此模块可能未被训练, "
                f"检查 requires_grad 和损失函数"
            )
        elif flag["type"] == "unstable":
            recommendations.append(
                f"[{flag['module']}] ({flag['role']}): 梯度不稳定 — 方差过大, "
                f"考虑降低学习率或使用梯度累积"
            )

    return {
        "flags": flags,
        "recommendations": recommendations,
        "grad_stats": grad_stats,
        "param_stats": param_stats,
    }


def print_report(result):
    """Print diagnosis report to stdout."""
    print("\n" + "=" * 60)
    print("Gradient & Parameter Norm Diagnosis Report")
    print("=" * 60)

    # Grad stats
    print("\n--- Gradient Norm Statistics ---")
    print(f"{'Module':<40} {'Role':<20} {'Mean':>10} {'Std':>10} {'Min':>10} {'Max':>10} {'N':>5}")
    print("-" * 105)
    for name, stats in sorted(result["grad_stats"].items()):
        print(f"{name:<40} {stats['role']:<20} {stats['mean']:>10.2e} {stats['std']:>10.2e} "
              f"{stats['min']:>10.2e} {stats['max']:>10.2e} {stats['count']:>5}")

    # Param stats
    if result["param_stats"]:
        print("\n--- Parameter Norm Statistics ---")
        print(f"{'Module':<40} {'Role':<20} {'Mean L2':>10} {'Min':>10} {'Max':>10} {'N':>5}")
        print("-" * 95)
        for name, stats in sorted(result["param_stats"].items()):
            print(f"{name:<40} {stats['role']:<20} {stats['mean']:>10.2e} "
                  f"{stats['min']:>10.2e} {stats['max']:>10.2e} {stats['count']:>5}")

    # Flags
    if result["flags"]:
        print("\n--- Flagged Issues ---")
        for flag in result["flags"]:
            icon = {"high": "!!!", "medium": "!! ", "low": "!  "}.get(flag["severity"], "   ")
            print(f"  [{icon}] {flag['type'].upper()}: [{flag['module']}] ({flag['role']})")
            print(f"       {flag['detail']}")
    else:
        print("\n--- No issues detected ---")

    # Recommendations
    if result["recommendations"]:
        print("\n--- Recommendations ---")
        for i, rec in enumerate(result["recommendations"], 1):
            print(f"  {i}. {rec}")

    print("\n" + "=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Diagnose gradient and parameter norms")
    parser.add_argument("--source", choices=["local", "wandb"], required=True,
                        help="Data source: local CSV or WandB")
    parser.add_argument("--log-dir", help="Path to gradient_logs directory (for local source)")
    parser.add_argument("--entity", help="WandB entity (for wandb source)")
    parser.add_argument("--project", help="WandB project (for wandb source)")
    parser.add_argument("--run", help="WandB run ID (for wandb source)")
    parser.add_argument("--sample-rate", type=int, default=1,
                        help="Only load every N-th record (default: 1 = all)")
    parser.add_argument("--epochs", help="Comma-separated epoch numbers to analyze (e.g., 1,5,10)")
    parser.add_argument("--role-map", help="Path to role_map.json file")
    parser.add_argument("--threshold-min", type=float, default=1e-7,
                        help="Gradient norm minimum threshold for vanishing detection")
    parser.add_argument("--threshold-max", type=float, default=1e3,
                        help="Gradient norm maximum threshold for exploding detection")
    parser.add_argument("--output", help="Save report as JSON to this path")

    args = parser.parse_args()

    # Parse epochs
    epochs = None
    if args.epochs:
        epochs = set(int(e.strip()) for e in args.epochs.split(","))

    # Load data
    if args.source == "local":
        if not args.log_dir:
            print("Error: --log-dir required for local source", file=sys.stderr)
            sys.exit(1)
        grad_data, param_data, metadata = load_local_csv(
            args.log_dir, sample_rate=args.sample_rate, epochs=epochs
        )
    else:
        if not all([args.entity, args.project, args.run]):
            print("Error: --entity, --project, --run required for wandb source", file=sys.stderr)
            sys.exit(1)
        grad_data, param_data, metadata = load_wandb_data(
            args.entity, args.project, args.run,
            sample_rate=args.sample_rate, epochs=epochs
        )

    # Load role map override
    if args.role_map:
        with open(args.role_map) as f:
            role_map = json.load(f)
            metadata.setdefault("module_roles", {}).update(role_map)

    # Run diagnosis
    result = diagnose(
        grad_data, param_data, metadata,
        grad_threshold=(args.threshold_min, args.threshold_max)
    )

    # Print report
    print_report(result)

    # Save JSON if requested
    if args.output:
        with open(args.output, "w") as f:
            json.dump(result, f, indent=2, default=str)
        print(f"\nReport saved to {args.output}")


if __name__ == "__main__":
    main()
