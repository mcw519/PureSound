"""End-to-end dataset generation, split isolation and held-out training."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from puresound.audio.rir.scene.device import DEVICE_PRESETS
from puresound.dataset.world import WorldDataset, build_dataset, variants, mine_failures
from puresound.evaluation.world_search import WorldCase, evaluate_versions, save_case
from tools.benchmark_world import fixture


def family(n):
    spec, _ = fixture("static", "v2")
    src = replace(spec.sources[0], gain_db=-n, repeat=False)
    spec = replace(
        spec, max_order=0, late_reverb=False, duration_s=0.4, seed=n, sources=(src,)
    )
    return WorldCase(
        spec,
        {src.asset_id: np.random.default_rng(n).normal(0, 0.02, 6000)},
        f"speaker-{n}",
    )


def splits():
    return dict(train=[family(0)], validation=[family(1)], test=[family(2)])


def test_dataset_exports_both_domains_but_trains_on_device_reference(tmp_path):
    case = family(0)
    scene = replace(case.scene, device=DEVICE_PRESETS["smartphone"])
    root = tmp_path / "device"
    row = build_dataset(root, {"train": [replace(case, scene=scene)]})["items"][0]
    assert row["reference"] == "reference-target"
    assert row["sha256"]["acoustic-reference-target"] != row["sha256"]["reference-target"]
    assert "acoustic-reference-source-speaker-a" in row["files"]
    sample = WorldDataset(root, "train")[0]
    for key, track in (("clean_speech", "reference-target"), ("noisy_speech", "input")):
        wave, _ = sf.read(root / row["files"][track], dtype="float32")
        np.testing.assert_array_equal(sample[key].numpy(), wave)


def test_parallel_manifest_and_audio(tmp_path):
    cases = splits()
    a = build_dataset(tmp_path / "serial", cases)
    b = build_dataset(tmp_path / "parallel", cases, workers=2)
    assert a == b
    row = a["items"][0]
    assert {
        "input",
        "dry-speaker-a",
        "source-speaker-a",
        "reference-target",
        "reference-source-speaker-a",
    } <= set(row["files"])
    meta = json.loads((tmp_path / "serial" / row["metadata"]).read_text())
    assert meta["asset_hashes"] == row["asset_hashes"]
    for file in row["files"].values():
        assert sf.info(tmp_path / "serial" / file).subtype == "FLOAT"
    dataset = WorldDataset(tmp_path / "parallel", "train")
    sample = dataset[0]
    assert sample["clean_speech"].shape == sample["noisy_speech"].shape
    from puresound.dataset.kaldi_base import KaldiFormBaseDataset

    legacy = KaldiFormBaseDataset(str(tmp_path / "parallel/train"))[0]
    np.testing.assert_allclose(
        legacy["noisy_speech"], sample["noisy_speech"], atol=1e-6
    )
    sf.write(tmp_path / "parallel" / row["files"]["input"], np.zeros(16000), 16000)
    with pytest.raises(ValueError, match="mismatch"):
        dataset[0]


@pytest.mark.parametrize("field", ["group", "assets", "scene"])
def test_isolation_and_failed_build_not_published(tmp_path, field):
    cases = splits()
    cases["test"] = [replace(family(2), **{field: getattr(family(0), field)})]
    with pytest.raises(ValueError, match="overlaps"):
        build_dataset(tmp_path / "set", cases)
    assert not (tmp_path / "set").exists()


def test_reproducible_augmentation_and_mining(tmp_path):
    case = family(0)
    a = list(variants(case, 2, 42))
    assert a[0].scene.to_dict() == next(variants(case, 1, 42)).scene.to_dict()
    assert a[0].scene.seed != a[1].scene.seed
    assert all(item.group == case.group for item in a)
    report = evaluate_versions(
        case, {"mute": lambda x, sr: x * 0, "pass": lambda x, sr: x}
    )
    path = tmp_path / "hard.npz"
    save_case(path, case, report)
    assert len(list(mine_failures([path, path], model="mute"))) == 1
    assert not list(mine_failures([path], model="pass"))
    with pytest.raises(ValueError, match="model"):
        list(mine_failures([path], model="missing"))


def test_mined_recording_checks_all_tracks_without_rerendering(tmp_path, monkeypatch):
    from puresound.dataset import world
    from puresound.evaluation.world_search import CASE_VERSION, replay

    case = family(0)
    path = tmp_path / "failed.npz"
    models = {"mute": lambda x, sr: x * 0}
    baseline = evaluate_versions(case, models)
    save_case(path, case, baseline)
    (mined,) = mine_failures([path], model="mute")
    (variant,) = variants(mined, 1, 42)
    render = world.render_dynamic_scene
    calls = []

    def render_once(*args, **kwargs):
        calls.append(1)
        return render(*args, **kwargs)

    monkeypatch.setattr(world, "render_dynamic_scene", render_once)
    splits = {"train": [mined, variant]}
    manifest = build_dataset(tmp_path / "serial", splits, strict=True)
    assert len(calls) == 2
    original, augmented = manifest["items"]
    source = original["regression"]
    assert source["file"] == path.name
    assert source["version"] == CASE_VERSION and source["model"] == "mute"
    assert source["policy"] == "target" and source["threshold_db"] == 3
    assert source["input_sha256"] == baseline["input_sha256"]
    assert source["reference_sha256"] == baseline["reference_sha256"]
    assert source["renderer"] == baseline["renderer"]
    assert original["renderer_drift"] == replay(path, models)["renderer_drift"]
    assert original["renderer_drift"]["status"] == "identical"
    assert augmented["regression"] == source
    assert augmented["renderer_drift"]["status"] == "augmented"
    assert "tracks" not in augmented["renderer_drift"]
    assert variant.regression_audio is None
    assert build_dataset(tmp_path / "parallel", splits, workers=2, strict=True) == manifest


@pytest.mark.parametrize("change", ["input", "target", "near", "speech", "length"])
def test_mined_v2_drift_matches_replay_and_strict_refuses_publication(tmp_path, change):
    from puresound.audio.rir.render.dynamic import render_dynamic_scene
    from puresound.evaluation.world_search import replay

    case = family(0)
    stored = render_dynamic_scene(case.scene, case.assets)
    if change == "length":
        stored = replace(
            stored, mixture=np.pad(stored.mixture, (0, 1)),
            references={k: np.pad(v, (0, 1)) for k, v in stored.references.items()},
        )
    else:
        signal = stored.mixture if change == "input" else stored.references[change]
        signal[0] += 0.001
    models = {"mute": lambda x, sr: x * 0}
    path = tmp_path / "changed.npz"
    save_case(path, case, evaluate_versions(case, models, render=stored))
    (mined,) = mine_failures([path], model="mute", threshold_db=200)
    with pytest.warns(UserWarning, match="changed.npz"):
        result = build_dataset(tmp_path / "compared", {"train": [mined]})
    row = result["items"][0]
    drift = row["renderer_drift"]
    assert drift == replay(path, models)["renderer_drift"]
    assert drift["status"] == "changed"
    assert set(drift["tracks"]) == {
        "input", "reference-target", "reference-near", "reference-speech",
    }
    for name, track in drift["tracks"].items():
        assert track["current_sha256"] == row["sha256"][name]
    if change == "length":
        assert drift["tracks"]["input"]["length_delta_samples"] == -1
        assert drift["error_db"]["input"] is None
    else:
        key = "input" if change == "input" else f"reference-{change}"
        assert drift["error_db"][key] is not None
        assert not drift["tracks"][key]["sha256_match"]
    dest = tmp_path / "strict"
    with pytest.raises(ValueError, match="changed.npz"):
        build_dataset(dest, {"train": [mined]}, strict=True)
    assert not dest.exists()


def test_v1_mining_verifies_original_at_build_and_allows_variants(tmp_path):
    case = family(0)
    report = evaluate_versions(case, {"old": lambda x, sr: x * 0})
    scene = case.scene.to_dict()
    scene["render_settings"].update(surface_scattering=False, scattering_branches=4)
    baseline = dict(
        scene=scene,
        assets=case.hashes,
        renderer="old",
        input_sha256=report["input_sha256"],
        models=report["models"],
    )
    path = tmp_path / "v1.npz"
    record = dict(
        version="puresound.world-regression.v1",
        scene=scene,
        baseline=baseline,
        group=case.group,
    )
    np.savez(
        path,
        record=json.dumps(record),
        **{f"clip_{k}": case.assets[k].astype("<f4") for k in case.hashes},
    )
    (mined,) = mine_failures([path, path], model="old")
    (variant,) = variants(mined, 1, 42)
    assert variant.legacy_input_sha256 is None
    output = build_dataset(tmp_path / "paired", {"train": [mined, variant]}, strict=True)
    assert output["items"][0]["input_sha256"] == baseline["input_sha256"]
    original, augmented = output["items"]
    assert original["regression"]["version"] == record["version"]
    assert original["renderer_drift"]["status"] == "input_verified"
    assert original["renderer_drift"]["original_references_verified"] is False
    assert augmented["renderer_drift"]["status"] == "augmented"
    assert len(WorldDataset(tmp_path / "paired", "train")) == 2
    changed = replace(mined, legacy_input_sha256="0" * 64)
    with pytest.raises(ValueError, match="v1 input hash mismatch"):
        build_dataset(tmp_path / "changed", {"train": [changed]})
    assert not (tmp_path / "changed").exists()


@pytest.mark.parametrize("architecture", ["gain", "dpcrn_mamba"])
def test_lightning_retraining_and_held_out_regression(tmp_path, monkeypatch, architecture):
    import torch
    from types import SimpleNamespace
    from puresound.system.base import BaseLightningModule
    from puresound.system.runner import run_training
    from puresound.system.world_regression import regression_callback, world_loaders

    class Gain(BaseLightningModule):
        def __init__(self):
            super().__init__()
            self.gain = torch.nn.Parameter(torch.tensor(0.3))

        def forward(self, x):
            return self.gain * x

        def training_step(self, batch, batch_idx):
            loss = (self(batch["noisy_speech"]) - batch["clean_speech"]).square().mean()
            self.puresound_logging.update({"epoch_train_loss": loss.item()})
            return loss

        def validation_step(self, batch, batch_idx):
            return self(batch["noisy_speech"])

        def get_total_param_groups(self):
            return {"all": {"params": self.parameters(), "lr_factor": 1.0}}

    root = tmp_path / "set"
    cases = splits()
    hard = family(3)
    bundle = tmp_path / "failure.npz"
    save_case(bundle, hard, evaluate_versions(hard, {"mute": lambda x, sr: x * 0}))
    cases["train"].extend(mine_failures([bundle], model="mute"))
    manifest = build_dataset(root, cases)
    train, valid = world_loaders(root)
    with pytest.raises(ValueError):
        regression_callback(train, train)
    loss_configs = []
    if architecture == "dpcrn_mamba":
        import yaml

        from puresound.recipes import init_siso_model
        from puresound.system import world_regression

        # Load the real model architecture, including the shipped 512/160 frame
        # geometry. Keep the smoke test independent of external corpora and weights.
        model_config = (
            Path(__file__).resolve().parents[2]
            / "egs/noise_suppression/config/train_dpcrn_mamba_s0.yaml"
        )
        model = init_siso_model(yaml.safe_load(model_config.read_text())["model"])
        loss_configs.append(SimpleNamespace(type="SDRLoss", args={}, weighted=1.0))
        held_out = WorldDataset(root, "test")[0]["noisy_speech"]
        assert held_out.numel() == 8020
        with torch.inference_mode():
            assert model.eval()(held_out.unsqueeze(0)).size(-1) == 7872
        model.train()
        score_lengths = []
        reference_metrics = world_regression.reference_metrics

        def record_scoring(reference, estimate, sr):
            score_lengths.append((reference.size, estimate.size))
            return reference_metrics(reference, estimate, sr)

        monkeypatch.setattr(world_regression, "reference_metrics", record_scoring)
    else:
        model = Gain()
    recipe = SimpleNamespace(
        task="noise_suppression",
        model=None,
        loss_func=loss_configs,
        vad_label=None,
        curriculum=None,
        optimizer=SimpleNamespace(
            type="SGD", learning_rate=50.0 if architecture == "gain" else 0.001, args={}
        ),
        scheduler=SimpleNamespace(type="StepLR", args={"step_size": 10}, warmup_step=1),
        trainer=SimpleNamespace(
            num_gpus=0,
            find_unused_parameters=False,
            train_iter_per_epoch=2,
            valid_iter_per_epoch=1,
            work_folder=str(tmp_path),
            lightning_trainer_args={
                "max_epochs": 1,
                "enable_progress_bar": False,
                "enable_model_summary": False,
            },
        ),
    )
    args = SimpleNamespace(pretrained_ckpt_path=None, ckpt_path=None)
    run_training(args, recipe, train, valid, init_model=lambda config: model)
    report = json.loads(next(tmp_path.rglob("world-regression.json")).read_text())
    assert list(tmp_path.rglob("*.ckpt"))
    assert report["global_step"] == 2
    assert (
        set(report["before"]) == set(report["after"]) == {manifest["items"][-1]["id"]}
    )
    if architecture == "gain":
        assert report["changes"]["snr_db"]["mean_change"] > 0
    else:
        assert score_lengths == [(8020, 8020), (8020, 8020)]
        assert not model.preserve_waveform_length
        model.preserve_waveform_length = True
        with torch.inference_mode():
            for length in (100, 512, 7872, 8020):
                output = model.eval()(held_out[:length].unsqueeze(0))
                assert output.shape == (1, length)
                assert torch.isfinite(output).all()


def test_package_and_mined_cases_into_one_dataset(tmp_path):
    from tools.build_world_dataset import generate
    from puresound.web.world import render_report, world_zip
    from puresound.web.server import _float_wav

    entries = []
    for i, split in enumerate(("train", "validation", "test")):
        item = family(i)
        result = render_report(item.scene, item.assets, None, None, lambda *_: None)
        package = tmp_path / f"{split}.zip"
        package.write_bytes(world_zip(*result, _float_wav))
        entries.append(
            dict(
                split=split, package=package.name, group=item.group, variants=int(not i)
            )
        )
    hard = family(4)
    folder = tmp_path / "failures"
    folder.mkdir()
    save_case(
        folder / "case.npz",
        hard,
        evaluate_versions(hard, {"mute": lambda x, sr: x * 0}),
    )
    entries.append(dict(split="train", failures="failures", model="mute"))
    path = tmp_path / "plan.json"
    path.write_text(
        json.dumps(
            dict(
                version="puresound.world-plan.v1",
                seed=10,
                entries=entries,
                policy="target",
            )
        )
    )
    assert len(generate(path, tmp_path / "built")["items"]) == 5
    assert len(WorldDataset(tmp_path / "built", "train")) == 3


def test_held_out_silence_excluded_from_improvement(tmp_path):
    from types import SimpleNamespace

    import torch

    from puresound.system.world_regression import WorldRegression

    class Switch(torch.nn.Module):
        device = torch.device("cpu")
        muted = False

        def forward(self, x):
            return torch.zeros_like(x) if self.muted else x

    root = tmp_path / "dataset"
    build_dataset(root, splits())
    callback = WorldRegression(root)
    trainer = SimpleNamespace(log_dir=tmp_path, global_step=1, is_global_zero=True)
    model = Switch()
    callback.on_train_start(trainer, model)
    model.muted = True
    callback.on_train_end(trainer, model)
    report = json.loads((tmp_path / "world-regression.json").read_text())
    assert report["changes"]["si_sdr_db"] == {
        "count": 0,
        "before_unscored": 0,
        "after_unscored": 1,
        "mean_change": None,
    }
    # The 0.375 s speech clip is too short even with the propagation tail.
    assert report["changes"]["stoi"] == {
        "count": 0,
        "before_unscored": 1,
        "after_unscored": 1,
        "mean_change": None,
    }


def test_held_out_silent_reference_is_unscored(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import torch

    from puresound.system.world_regression import METRICS, WorldRegression

    class Mute(torch.nn.Module):
        device = torch.device("cpu")

        def forward(self, x):
            return torch.zeros_like(x)

    root = tmp_path / "dataset"
    build_dataset(root, splits())
    read = WorldDataset.__getitem__

    def silent(self, index):
        row = read(self, index)
        return dict(row, clean_speech=torch.zeros_like(row["clean_speech"]))

    # A scene whose target is silent, e.g. a noise-only row.
    monkeypatch.setattr(WorldDataset, "__getitem__", silent)
    callback = WorldRegression(root)
    trainer = SimpleNamespace(log_dir=tmp_path, global_step=1, is_global_zero=True)
    callback.on_train_start(trainer, Mute())
    (row,) = callback.before.values()
    assert row["scores"] == dict.fromkeys(METRICS)
