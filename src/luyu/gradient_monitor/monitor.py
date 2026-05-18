#!/usr/bin/env python3
"""Gradient and parameter norm monitor for PyTorch models.

Architecture-aware, dual storage (WandB or local CSV), selective module monitoring.

Usage:
    from gradient_monitor import GradientMonitor

    monitor = GradientMonitor(
        model,
        module_role_map={"backbone": "image_encoder", "head": "classifier"},
        local_dir="./gradient_logs/",
    )
    for epoch in range(num_epochs):
        for batch in dataloader:
            loss = model(batch)
            loss.backward()
            monitor.step(epoch, iteration)
            optimizer.step()
    monitor.diagnose()
    monitor.close()
"""

import fnmatch
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch.distributed as dist


def _is_leaf_module(module):
    """Check if module has no children with parameters."""
    children_with_params = [
        m for m in module.children() if any(p.requires_grad for p in m.parameters(recurse=False))
    ]
    return len(children_with_params) == 0


def _auto_sample_modules(named_modules, max_per_group=5):
    """Group modules by structural pattern and sample representative ones.

    E.g., transformer.layer.0..23 -> sample layers 0, 6, 12, 18, 23.
    """
    # Group by prefix pattern (strip trailing numeric index)
    groups = defaultdict(list)
    for name, module in named_modules:
        # Match patterns like "backbone.layer.0", "encoder.blocks.5"
        match = re.match(r"^(.*?)(\d+)$", name)
        if match:
            prefix = match.group(1).rstrip(".")
            idx = int(match.group(2))
            groups[prefix].append((idx, name, module))
        else:
            groups[name].append((0, name, module))

    selected = []
    for prefix, items in groups.items():
        items.sort(key=lambda x: x[0])
        if len(items) <= max_per_group:
            selected.extend((name, module) for _, name, module in items)
        else:
            # Sample: first, 25%, 50%, 75%, last
            indices = [0, len(items) // 4, len(items) // 2, 3 * len(items) // 4, len(items) - 1]
            indices = sorted(set(indices))
            selected.extend((items[i][1], items[i][2]) for i in indices)
    return selected


def _match_patterns(name, patterns):
    """Check if name matches any glob pattern."""
    return any(fnmatch.fnmatch(name, p) for p in patterns)


class GradientMonitor:
    """Hook-based gradient and parameter norm monitor for PyTorch models.

    Args:
        model: PyTorch model to monitor.
        wandb_project: WandB project name. If None, uses local CSV storage.
        wandb_entity: WandB entity (username/team). Defaults to env var or "luyu123_hust".
        log_interval: Compute and log parameter norms every N steps.
        grad_threshold: (min, max) thresholds for gradient norm diagnosis.
        module_role_map: Dict mapping module name patterns to semantic roles.
            E.g., {"backbone": "image_encoder", "head": "classifier"}.
        local_dir: Directory for local CSV storage. Default: ./gradient_logs/.
        monitor_modules: List of module name patterns to monitor. If None, auto-samples
            strategic modules from repeated structures.
        rank: Process rank for distributed training. Only rank 0 logs. If None, auto-detects.
    """

    def __init__(
        self,
        model,
        wandb_project=None,
        wandb_entity=None,
        log_interval=10,
        grad_threshold=(1e-7, 1e3),
        module_role_map=None,
        local_dir=None,
        monitor_modules=None,
        rank=None,
    ):
        self.model = model
        self.log_interval = log_interval
        self.grad_threshold = grad_threshold
        self.module_role_map = module_role_map or {}
        self.step_count = 0
        self.current_epoch = 0
        self._closed = False

        # Distributed: only rank 0 logs
        if rank is not None:
            self.rank = rank
        elif dist.is_available() and dist.is_initialized():
            self.rank = dist.get_rank()
        else:
            self.rank = 0

        # Select modules to monitor
        self.monitored_modules = self._select_modules(model, monitor_modules)

        # Resolve roles for each monitored module
        self.module_roles = {}
        for name, module in self.monitored_modules:
            self.module_roles[name] = self._resolve_role(name)

        # Storage backend
        self.use_wandb = False
        self.local_dir = None
        self._csv_grad = None
        self._csv_param = None
        self._wandb_run = None

        if wandb_project and self.rank == 0:
            try:
                import wandb
                entity = wandb_entity or os.environ.get("WANDB_ENTITY", "luyu123_hust")
                self._wandb_run = wandb.init(project=wandb_project, entity=entity, reinit=True)
                self.use_wandb = True
            except Exception:
                pass  # Fall back to local

        if not self.use_wandb and self.rank == 0:
            self.local_dir = Path(local_dir or "./gradient_logs")
            self.local_dir.mkdir(parents=True, exist_ok=True)
            self._init_local_storage()

        # Buffers for current step
        self._grad_buffer = {}  # module_name -> grad_norm
        self._param_buffer = {}  # module_name -> (l1, l2)

        # History for diagnosis (kept in memory for recent window)
        self._grad_history = defaultdict(list)  # module_name -> [(step, norm)]
        self._param_history = defaultdict(list)  # module_name -> [(step, l1, l2)]

    def _select_modules(self, model, monitor_modules):
        """Select which modules to monitor based on patterns or auto-sampling."""
        all_named = [(name, m) for name, m in model.named_modules() if name]

        if monitor_modules:
            # Filter by user-specified patterns
            selected = []
            for name, module in all_named:
                if _match_patterns(name, monitor_modules) and _is_leaf_module(module):
                    selected.append((name, module))
            # If no leaf matches, try non-leaf
            if not selected:
                for name, module in all_named:
                    if _match_patterns(name, monitor_modules):
                        selected.append((name, module))
            return selected

        # Auto-sample: filter to leaf modules with parameters, then sample
        leaf_modules = [(name, m) for name, m in all_named if _is_leaf_module(m) and list(m.parameters(recurse=False))]
        if len(leaf_modules) <= 10:
            return leaf_modules
        return _auto_sample_modules(leaf_modules, max_per_group=5)

    def _resolve_role(self, module_name):
        """Resolve semantic role for a module name using pattern matching.

        Matching rules:
        - Pattern "layer1" matches "layer1.0.conv1" (prefix with dot)
        - Pattern "conv1" matches only "conv1" (exact component), not "layer1.0.conv1"
        - Pattern "fc" matches only "fc" (exact component), not "layer1.fc1"
        """
        best_role = "unknown"
        best_len = 0
        for pattern, role in self.module_role_map.items():
            # Exact component match: pattern is a dot-separated part of module_name
            parts = module_name.split(".")
            if pattern in parts:
                if len(pattern) > best_len:
                    best_role = role
                    best_len = len(pattern)
            # Prefix match: module_name starts with pattern followed by "."
            elif module_name.startswith(pattern + "."):
                if len(pattern) > best_len:
                    best_role = role
                    best_len = len(pattern)
            # Glob pattern match (explicit wildcards)
            elif "*" in pattern or "?" in pattern or "[" in pattern:
                if fnmatch.fnmatch(module_name, pattern):
                    if len(pattern) > best_len:
                        best_role = role
                        best_len = len(pattern)
        return best_role

    def _init_local_storage(self):
        """Initialize local CSV files and metadata."""
        # Write metadata
        meta = {
            "module_roles": self.module_roles,
            "monitored_modules": [name for name, _ in self.monitored_modules],
            "grad_threshold": list(self.grad_threshold),
            "log_interval": self.log_interval,
        }
        with open(self.local_dir / "metadata.json", "w") as f:
            json.dump(meta, f, indent=2)

        # Init CSV files
        grad_path = self.local_dir / "grad_norms.csv"
        param_path = self.local_dir / "param_norms.csv"

        if not grad_path.exists():
            with open(grad_path, "w") as f:
                f.write("step,epoch,module_name,role,grad_norm\n")
        if not param_path.exists():
            with open(param_path, "w") as f:
                f.write("step,epoch,module_name,role,param_l1,param_l2\n")

        self._grad_path = grad_path
        self._param_path = param_path

    def _compute_grad_norms(self):
        """Compute gradient norms for all monitored modules."""
        for name, module in self.monitored_modules:
            total_norm = 0.0
            for p in module.parameters(recurse=False):
                if p.grad is not None:
                    total_norm += p.grad.data.norm(2).item() ** 2
            total_norm = total_norm ** 0.5
            self._grad_buffer[name] = total_norm

    def _compute_param_norms(self):
        """Compute parameter L1 and L2 norms for all monitored modules."""
        for name, module in self.monitored_modules:
            l1, l2 = 0.0, 0.0
            for p in module.parameters(recurse=False):
                l1 += p.data.abs().sum().item()
                l2 += p.data.norm(2).item() ** 2
            l2 = l2 ** 0.5
            self._param_buffer[name] = (l1, l2)

    def step(self, epoch, iteration):
        """Call after loss.backward() to log gradient norms.

        Also computes parameter norms every log_interval steps.
        """
        if self.rank != 0:
            return

        self.current_epoch = epoch
        self.step_count += 1

        # Always compute grad norms (they're available after backward)
        self._compute_grad_norms()

        # Parameter norms only every log_interval steps
        compute_param = (self.step_count % self.log_interval == 0)
        if compute_param:
            self._compute_param_norms()

        # Log
        if self.use_wandb:
            self._log_wandb(compute_param)
        else:
            self._log_local(compute_param)

        # Update history buffers (keep last 200 steps per module for diagnosis)
        for name, norm in self._grad_buffer.items():
            self._grad_history[name].append((self.step_count, norm))
            if len(self._grad_history[name]) > 200:
                self._grad_history[name] = self._grad_history[name][-200:]

        if compute_param:
            for name, (l1, l2) in self._param_buffer.items():
                self._param_history[name].append((self.step_count, l1, l2))
                if len(self._param_history[name]) > 200:
                    self._param_history[name] = self._param_history[name][-200:]

    def _log_wandb(self, compute_param):
        """Log metrics to WandB."""
        import wandb
        log_dict = {}
        for name, norm in self._grad_buffer.items():
            log_dict[f"grad_norm/{name}"] = norm
        if compute_param:
            for name, (l1, l2) in self._param_buffer.items():
                log_dict[f"param_l1/{name}"] = l1
                log_dict[f"param_l2/{name}"] = l2
        log_dict["monitor/step"] = self.step_count
        log_dict["monitor/epoch"] = self.current_epoch
        wandb.log(log_dict, step=self.step_count)

    def _log_local(self, compute_param):
        """Append metrics to local CSV files."""
        with open(self._grad_path, "a") as f:
            for name, norm in self._grad_buffer.items():
                role = self.module_roles.get(name, "unknown")
                f.write(f"{self.step_count},{self.current_epoch},{name},{role},{norm}\n")

        if compute_param:
            with open(self._param_path, "a") as f:
                for name, (l1, l2) in self._param_buffer.items():
                    role = self.module_roles.get(name, "unknown")
                    f.write(f"{self.step_count},{self.current_epoch},{name},{role},{l1},{l2}\n")

    def diagnose(self, sample_rate=10):
        """Run architecture-aware diagnosis on recent data.

        Args:
            sample_rate: Only analyze every N-th step to save context.

        Returns:
            dict with flagged modules and recommendations.
        """
        if self.rank != 0:
            return {}

        flags = []
        recommendations = []

        # Analyze gradient norms
        grad_stats = {}
        for name, history in self._grad_history.items():
            sampled = history[::sample_rate]
            if not sampled:
                continue
            norms = [h[1] for h in sampled]
            mean_norm = sum(norms) / len(norms)
            std_norm = (sum((n - mean_norm) ** 2 for n in norms) / len(norms)) ** 0.5
            min_norm = min(norms)
            max_norm = max(norms)
            grad_stats[name] = {
                "mean": mean_norm, "std": std_norm,
                "min": min_norm, "max": max_norm,
                "role": self.module_roles.get(name, "unknown"),
            }

            # Vanishing gradient
            if mean_norm < self.grad_threshold[0]:
                flags.append({
                    "module": name, "role": self.module_roles.get(name, "unknown"),
                    "type": "vanishing", "severity": "high",
                    "detail": f"Mean grad norm {mean_norm:.2e} < threshold {self.grad_threshold[0]:.2e}",
                })

            # Exploding gradient
            if max_norm > self.grad_threshold[1]:
                flags.append({
                    "module": name, "role": self.module_roles.get(name, "unknown"),
                    "type": "exploding", "severity": "high",
                    "detail": f"Max grad norm {max_norm:.2e} > threshold {self.grad_threshold[1]:.2e}",
                })

            # Unstable gradient
            if mean_norm > 0 and std_norm / mean_norm > 10:
                flags.append({
                    "module": name, "role": self.module_roles.get(name, "unknown"),
                    "type": "unstable", "severity": "medium",
                    "detail": f"Grad std/mean = {std_norm / mean_norm:.1f}x (high variance)",
                })

        # Analyze parameter norms
        param_stats = {}
        for name, history in self._param_history.items():
            sampled = history[::sample_rate]
            if not sampled:
                continue
            l2_norms = [h[2] for h in sampled]
            mean_l2 = sum(l2_norms) / len(l2_norms)
            param_stats[name] = {
                "mean_l2": mean_l2,
                "role": self.module_roles.get(name, "unknown"),
            }

            # Dead module: param norm unchanged
            if len(l2_norms) > 5:
                variation = max(l2_norms) - min(l2_norms)
                if mean_l2 > 0 and variation / mean_l2 < 1e-6:
                    flags.append({
                        "module": name, "role": self.module_roles.get(name, "unknown"),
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
                    "detail": f"Grad norm {weakest_norm:.2e} is {strongest_norm / max(weakest_norm, 1e-12):.0f}x smaller than {strongest} ({strongest_norm:.2e})",
                })

        # Generate recommendations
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

        result = {
            "flags": flags,
            "recommendations": recommendations,
            "grad_stats": grad_stats,
            "param_stats": param_stats,
        }

        # Print summary
        self._print_diagnosis(result)
        return result

    def _print_diagnosis(self, result):
        """Print diagnosis report to stdout."""
        print("\n" + "=" * 60)
        print("Gradient & Parameter Norm Diagnosis Report")
        print("=" * 60)

        # Grad stats table
        print("\n--- Gradient Norm Statistics ---")
        print(f"{'Module':<40} {'Role':<20} {'Mean':>10} {'Std':>10} {'Min':>10} {'Max':>10}")
        print("-" * 100)
        for name, stats in sorted(result["grad_stats"].items()):
            print(f"{name:<40} {stats['role']:<20} {stats['mean']:>10.2e} {stats['std']:>10.2e} "
                  f"{stats['min']:>10.2e} {stats['max']:>10.2e}")

        # Param stats table
        if result["param_stats"]:
            print("\n--- Parameter Norm Statistics ---")
            print(f"{'Module':<40} {'Role':<20} {'Mean L2':>10}")
            print("-" * 70)
            for name, stats in sorted(result["param_stats"].items()):
                print(f"{name:<40} {stats['role']:<20} {stats['mean_l2']:>10.2e}")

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

    def summary(self):
        """Print a brief summary of current monitoring state."""
        if self.rank != 0:
            return
        print(f"\n[GradientMonitor] Steps: {self.step_count}, Epoch: {self.current_epoch}")
        print(f"  Monitored modules: {len(self.monitored_modules)}")
        for name, module in self.monitored_modules:
            role = self.module_roles.get(name, "unknown")
            print(f"    {name} ({role})")

    def close(self):
        """Finish logging and generate final report."""
        if self._closed or self.rank != 0:
            return
        self._closed = True

        # Run final diagnosis
        result = self.diagnose(sample_rate=1)

        # Save summary
        if self.use_wandb and self._wandb_run:
            import wandb
            # Log summary as wandb summary
            for flag in result["flags"]:
                self._wandb_run.summary[f"flag/{flag['module']}/{flag['type']}"] = flag["detail"]
            self._wandb_run.finish()
        elif self.local_dir:
            summary_path = self.local_dir / "summary.json"
            with open(summary_path, "w") as f:
                json.dump(result, f, indent=2, default=str)
            print(f"\nSummary saved to {summary_path}")

    def __del__(self):
        if not self._closed:
            self.close()


def scan_model_modules(model):
    """Utility: print all modules with parameter counts for inspection.

    Useful for deciding which modules to monitor.
    """
    print(f"{'Module Name':<50} {'Type':<30} {'Params':>8} {'Leaf':>5}")
    print("-" * 95)
    for name, module in model.named_modules():
        if not name:
            continue
        num_params = sum(p.numel() for p in module.parameters(recurse=False))
        is_leaf = _is_leaf_module(module)
        if num_params > 0:
            print(f"{name:<50} {type(module).__name__:<30} {num_params:>8} {'Y' if is_leaf else 'N':>5}")
