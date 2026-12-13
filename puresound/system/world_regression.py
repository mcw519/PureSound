"""Lightning integration for before/after Acoustic World regression."""

import json
from pathlib import Path

from lightning.pytorch.callbacks import Callback
import numpy as np
import torch

from puresound.dataset.world import WorldDataset
from puresound.evaluation.reference import reference_metrics
from puresound.system.siso import EncDecMaskBase

METRICS = ("snr_db", "si_sdr_db", "correlation", "stoi", "pesq_wb")


def world_loaders(root, *, seed=0):
    """Build SISO input batches, keeping full propagation and decay tails."""
    train, valid = (WorldDataset(root, split) for split in ("train", "validation"))
    return (
        torch.utils.data.DataLoader(
            train,
            batch_size=1,
            shuffle=True,
            generator=torch.Generator().manual_seed(seed),
        ),
        torch.utils.data.DataLoader(valid, batch_size=1),
    )


def regression_callback(train_loader, valid_loader):
    train = getattr(train_loader, "dataset", None)
    if not isinstance(train, WorldDataset):
        return None
    valid = getattr(valid_loader, "dataset", None)
    if (
        train.split != "train"
        or not isinstance(valid, WorldDataset)
        or valid.split != "validation"
        or train.root.resolve() != valid.root.resolve()
    ):
        raise ValueError(
            "World training requires separate train and validation splits of one dataset"
        )
    return WorldRegression(train.root)


class WorldRegression(Callback):
    """Compare identical held-out mixtures before training and after the last update."""

    def __init__(self, root):
        self.held_out = WorldDataset(root, "test")
        self.before = None
        self._original_preserve_length = None

    def setup(self, trainer, pl_module, stage):
        if stage == "fit" and isinstance(pl_module, EncDecMaskBase):
            self._original_preserve_length = pl_module.preserve_waveform_length
            # Enable the same padding for train, validation and held-out evaluation.
            pl_module.preserve_waveform_length = True

    def teardown(self, trainer, pl_module, stage):
        if stage == "fit" and self._original_preserve_length is not None:
            pl_module.preserve_waveform_length = self._original_preserve_length
            self._original_preserve_length = None

    @torch.inference_mode()
    def _measure(self, module):
        training = module.training
        rows = {}
        try:
            module.eval()
            for index, row in enumerate(self.held_out.items):
                batch = self.held_out[index]
                x = batch["noisy_speech"].unsqueeze(0).to(module.device)
                estimate = module(x)
                if estimate.shape != x.shape or not torch.isfinite(estimate).all():
                    raise ValueError(
                        "held-out evaluation requires aligned finite SISO output"
                    )
                reference = batch["clean_speech"].numpy()
                scores = dict.fromkeys(METRICS)
                # A silent reference has no speech to score, as in world_metrics.
                if np.var(reference.astype(float)) > 1e-12:
                    scores = reference_metrics(
                        reference, estimate[0].float().cpu().numpy(), batch["sr"]
                    )
                rows[row["id"]] = {
                    "input_sha256": row["input_sha256"],
                    "scores": scores,
                }
        finally:
            module.train(training)
        return rows

    def on_train_start(self, trainer, pl_module):
        self.before = self._measure(pl_module)

    def on_train_end(self, trainer, pl_module):
        after = self._measure(pl_module)
        # Lightning may broadcast log_dir, so all ranks must participate.
        root = Path(trainer.log_dir or trainer.default_root_dir)
        if not trainer.is_global_zero:
            return
        changes = {}
        for name in METRICS:
            delta = []
            for key, row in after.items():
                a, b = self.before[key]["scores"][name], row["scores"][name]
                if a is not None and b is not None:
                    delta.append(b - a)
            changes[name] = {
                "count": len(delta),
                "before_unscored": sum(row["scores"][name] is None for row in self.before.values()),
                "after_unscored": sum(row["scores"][name] is None for row in after.values()),
                "mean_change": float(np.mean(delta)) if delta else None,
            }
        report = {
            "split": "test",
            "before": self.before,
            "after": after,
            "changes": changes,
            "global_step": trainer.global_step,
        }
        root.mkdir(parents=True, exist_ok=True)
        (root / "world-regression.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
