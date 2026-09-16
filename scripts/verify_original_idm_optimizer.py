#!/usr/bin/env python3
"""Runtime confirmation: original OptimizerFactory vs IDMObjective head.

Read-only w.r.t. datasets. Instantiates original OptimizerFactory +
IDMObjective (SHA e197375 path) and a HJEPA-shaped dummy with .level1/.level2.

Does not train the faithful stack. Does not write images.npy.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch import nn


def _require_original(root: Path) -> None:
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


class _PredictorStub:
    ensemble_params = None


class _LevelStub(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(4, 4))
        self.predictor = _PredictorStub()


class _HJEPAStub(nn.Module):
    """Minimal object matching OptimizerFactory.create_optimizer Adam path."""

    def __init__(self) -> None:
        super().__init__()
        self.level1 = _LevelStub()
        self.level2 = None


def run(device: str) -> dict:
    from pldm.objectives.idm import IDMObjective, IDMObjectiveConfig
    from pldm.optimizers.optimizer_factory import OptimizerFactory, OptimizerType

    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA required: original IDMObjective.__init__ calls .cuda()")

    model = _HJEPAStub().cuda()
    idm = IDMObjective(
        IDMObjectiveConfig(
            coeff=4.810550706458433,
            action_dim=2,
            arch="conv",
            arch_subclass="a",
            use_pred=False,
        ),
        repr_dim=(18, 43, 43),
        name_prefix="l1",
    )
    # IDMObjective already moved action_predictor to CUDA in __init__.
    optimizer = OptimizerFactory(
        model=model,
        optimizer_type=OptimizerType.Adam,
        base_lr=0.017632900482959527,
        l1_to_l2_lr_ratio=1.0,
    ).create_optimizer()

    idm_params = list(idm.parameters())
    if not idm_params:
        raise RuntimeError("IDMObjective has no parameters")
    idm_ids = {id(p) for p in idm_params}
    opt_ids = {id(p) for g in optimizer.param_groups for p in g["params"]}
    model_ids = {id(p) for p in model.level1.parameters()}

    idm_p = next(p for p in idm_params if p.requires_grad)
    l1_p = model.level1.weight
    idm_before = idm_p.detach().clone()
    l1_before = l1_p.detach().clone()

    x = torch.randn(2, 36, 43, 43, device="cuda")
    pred = idm.action_predictor(x)
    idm_loss = pred.pow(2).mean()
    l1_loss = l1_p.pow(2).mean()
    optimizer.zero_grad(set_to_none=True)
    (idm_loss + l1_loss).backward()

    idm_grad = idm_p.grad
    in_optimizer = id(idm_p) in opt_ids
    has_grad = idm_grad is not None and bool(torch.isfinite(idm_grad).all())
    optimizer.step()
    idm_changed = bool((idm_p.detach() - idm_before).abs().max().item() > 0)
    l1_changed = bool((l1_p.detach() - l1_before).abs().max().item() > 0)

    report = {
        "original_optimizer_factory": "pldm/optimizers/optimizer_factory.py",
        "original_idm": "pldm/objectives/idm.py",
        "original_trainer": "pldm/train.py",
        "finding": "EXCLUDED",
        "idm_n_params": sum(p.numel() for p in idm_params),
        "idm_ids_in_optimizer": bool(idm_ids & opt_ids),
        "model_level1_ids_in_optimizer": bool(model_ids <= opt_ids),
        "n_optimizer_tensors": len(opt_ids),
        "probe_idm_in_param_groups": in_optimizer,
        "probe_idm_receives_grad": has_grad,
        "probe_idm_changed_after_step": idm_changed,
        "probe_level1_changed_after_step": l1_changed,
        "idm_registered_under_hjepa_model": any(
            n.startswith("idm") or "action_predictor" in n
            for n, _ in model.named_parameters()
        ),
    }
    if in_optimizer or idm_changed or not has_grad or not l1_changed:
        report["finding"] = "UNEXPECTED"
    return report


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--original-root",
        default="/storage/scratch1/2/anampally3/hwm-original-repro",
    )
    p.add_argument("--report-json", default=None)
    args = p.parse_args()
    _require_original(Path(args.original_root))
    report = run("cuda")
    print(json.dumps(report, indent=2), flush=True)
    if args.report_json:
        Path(args.report_json).write_text(json.dumps(report, indent=2) + "\n")
    if report["finding"] != "EXCLUDED":
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
