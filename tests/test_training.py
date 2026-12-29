"""Training settings and explicit online W&B tracking (deviator.training, deviator.utils)."""
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import torch

pytest.importorskip("wandb")

import wandb  # noqa: E402

import train_benchmark  # noqa: E402
import train_hood  # noqa: E402
from deviator import utils  # noqa: E402
from deviator.data.dataset import Scalers, collate, subset  # noqa: E402
from deviator.training import TrainingConfig  # noqa: E402


def test_training_config_rejects_invalid_settings(tmp_path):
    for options in ({"num_epochs": 0}, {"batch_size": 1.5}, {"learning_rate": 0.0}, {"weight_decay": -1.0}):
        with pytest.raises(ValueError):
            TrainingConfig(output_dir=str(tmp_path), device="cpu", **options)
    config = TrainingConfig(output_dir=str(tmp_path / "run"), device="cpu")
    assert (tmp_path / "run").is_dir()
    assert config.describe()["optimizer"] == "AdamW"


def test_validation_loss_weights_every_point_equally(tmp_path):
    """A short last batch (the hood: 18 validation runs in batches of 8, 8 and 2) must not weigh its runs more."""
    import torch

    from deviator.training import Trainer

    class ZeroModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))

        def forward(self, mesh, mesh_batch, load, time, time_batch, batch_size):
            return torch.zeros_like(time) + self.weight

    def batch(responses):
        response = torch.tensor([value for run in responses for value in run])
        return {"mesh": torch.zeros(1, 3), "mesh_batch": torch.zeros(1, dtype=torch.long),
                "load": torch.zeros(len(responses), 3), "time": torch.zeros(len(response)),
                "time_batch": torch.zeros(len(response), dtype=torch.long), "batch_size": len(responses),
                "response": response}

    runs = [[1.0, 1.0], [1.0, 1.0], [3.0, 3.0]]
    scalers = SimpleNamespace(inverse_transform_response=lambda values: values)
    trainer = Trainer(ZeroModel(), [], [batch(runs[:2]), batch(runs[2:])],
                      TrainingConfig(output_dir=str(tmp_path), device="cpu"), scalers)
    loss, mae = trainer.validate()
    # Per point: (4 x 1 + 2 x 9) / 6; the old mean of the two batch means gave (1 + 9) / 2 = 5.
    assert loss == pytest.approx(22 / 6)
    assert mae == pytest.approx(10 / 6)
    trainer.val_loader = [batch(runs)]
    assert trainer.validate()[0] == pytest.approx(loss)


# ---------------------------------------------------------------------------------- W&B settings
def test_displacement_joins_the_samples_only_after_it_is_fitted(tmp_path):
    base = np.arange(12, dtype=np.float32).reshape(4, 3)
    meshes = [base.copy(), base.copy()]
    meshes[0][1, 2] += 3.0
    meshes[1][[2, 3], 0] -= 1.0
    data = {"meshes": meshes, "loads": np.array([[0, 1], [1, 0]], np.float32),
            "times": [np.arange(3, dtype=np.float32)] * 2, "responses": [np.arange(3, dtype=np.float32)] * 2,
            "samples": [1, 2]}
    scalers = Scalers()
    scalers.fit(meshes, data["loads"], data["times"], data["responses"])
    dataset = subset(data, [1, 2], scalers)
    plain = collate([dataset[0], dataset[1]])
    assert "displacement" not in plain
    scalers.save(tmp_path / "plain.joblib")
    assert Scalers.load_from(tmp_path / "plain.joblib").base_mesh is None

    description = scalers.fit_displacement(base, iter(meshes))
    scale = np.sqrt((9.0 + 1.0 + 1.0) / 3)  # three moved nodes
    assert description["scale_mm"] == pytest.approx(scale)
    batch = collate([dataset[0], dataset[1]])
    expected = (np.concatenate(meshes) - np.concatenate([base, base])) / scale
    np.testing.assert_allclose(batch["displacement"].numpy(), expected, rtol=1e-6)
    assert batch["displacement"].dtype == torch.float32
    assert all(torch.equal(batch[key], plain[key]) for key in plain if key != "batch_size")  # nothing else changes

    scalers.save(tmp_path / "scalers.joblib")
    loaded = Scalers.load_from(tmp_path / "scalers.joblib")
    np.testing.assert_array_equal(loaded.transform_displacement(meshes[0]), scalers.transform_displacement(meshes[0]))
    loaded.fit_displacement(base, meshes)  # a resumed run on the same data
    with pytest.raises(ValueError, match="differ from the resumed run's"):
        loaded.fit_displacement(base + 1, [mesh + 1 for mesh in meshes])
    with pytest.raises(ValueError, match="move no node"):
        Scalers().fit_displacement(base, [base])
    with pytest.raises(ValueError, match="same node rows"):
        Scalers().fit_displacement(base, [base[:3]])


def test_defaults_log_online_to_one_project():
    with mock.patch.dict(os.environ, {}, clear=True):
        hood = train_hood.parse_args([])
        benchmark = train_benchmark.parse_args(["--bundle", "B4_bundle.npz"])
    assert (hood.wandb_mode, hood.wandb_project, hood.wandb_entity) == ("online", "deviator", None)
    assert (benchmark.wandb_mode, benchmark.wandb_project) == ("online", "deviator")


def test_environment_settings_and_explicit_cli_overrides():
    environment = {"WANDB_MODE": "offline", "WANDB_PROJECT": "env-project", "WANDB_ENTITY": "env-team"}
    with mock.patch.dict(os.environ, environment, clear=True):
        defaults = train_hood.parse_args([])
        overrides = train_hood.parse_args(["--wandb-mode", "online", "--wandb-project", "cli-project",
                                           "--wandb-entity", "cli-team"])
    assert (defaults.wandb_mode, defaults.wandb_project, defaults.wandb_entity) == ("offline", "env-project", "env-team")
    assert (overrides.wandb_mode, overrides.wandb_project, overrides.wandb_entity) == (
        "online", "cli-project", "cli-team")


def test_invalid_environment_mode_can_be_explicitly_overridden():
    with mock.patch.dict(os.environ, {"WANDB_MODE": "typo"}, clear=True):
        with pytest.raises(SystemExit):
            train_hood.parse_args([])
        assert train_hood.parse_args(["--wandb-mode", "disabled"]).wandb_mode == "disabled"


# ------------------------------------------------------------------------------ initialize_wandb
def make_args(mode="online"):
    return SimpleNamespace(wandb_mode=mode, wandb_project="test-project", wandb_entity="test-team", run_name=None)


def make_run(mode="online"):
    run = mock.Mock()
    run.id, run.name, run.project, run.entity = "abc123", "training-run", "test-project", "test-team"
    run.settings = SimpleNamespace(mode=mode)
    run.url = "https://wandb.ai/test-team/test-project/runs/abc123"
    return run


def test_online_initialization_records_destination_and_epoch_metrics(tmp_path):
    initial_config = {"architecture": {"name": "Deviator"}}
    run = make_run()
    with mock.patch.object(wandb, "init", return_value=run) as initialize:
        assert utils.initialize_wandb(make_args(), initial_config, tmp_path, mock.Mock()) is run
    initialize.assert_called_once()
    kwargs = initialize.call_args.kwargs
    assert {key: value for key, value in kwargs.items() if key != "settings"} == dict(
        project="test-project", entity="test-team", name=tmp_path.name, config=initial_config, dir=str(tmp_path),
        mode="online")
    assert kwargs["settings"].init_timeout == utils.WANDB_INIT_TIMEOUT_SECONDS
    run.define_metric.assert_any_call("epoch")
    for metric in ("train/loss", "val/loss", "val/mae", "lr"):
        run.define_metric.assert_any_call(metric, step_metric="epoch")
    metadata = json.loads((tmp_path / "wandb_run.json").read_text(encoding="utf-8"))
    assert (metadata["id"], metadata["url"], metadata["mode"], metadata["project"], metadata["entity"]) == (
        run.id, run.url, "online", run.project, run.entity)
    run.finish.assert_not_called()


@pytest.mark.parametrize("mode", ["offline", "disabled"])
def test_local_modes_are_recorded_without_claiming_an_online_url(tmp_path, mode):
    with mock.patch.object(wandb, "init", return_value=make_run(mode)):
        utils.initialize_wandb(make_args(mode), {}, tmp_path, mock.Mock())
    metadata = json.loads((tmp_path / "wandb_run.json").read_text(encoding="utf-8"))
    assert metadata["mode"] == mode and metadata["url"] is None


def test_failed_online_initialization_retries_then_surfaces_error_without_local_fallback(tmp_path):
    error = RuntimeError("authentication failed")
    logger = mock.Mock()
    with mock.patch.object(wandb, "init", side_effect=error) as initialize, \
            mock.patch.object(utils.time, "sleep") as sleep:
        with pytest.raises(RuntimeError, match="W&B initialization failed") as raised:
            utils.initialize_wandb(make_args(), {}, tmp_path, logger)
    assert raised.value.__cause__ is error
    assert initialize.call_count == utils.WANDB_INIT_ATTEMPTS
    assert all(call.kwargs["mode"] == "online" for call in initialize.call_args_list)
    assert sleep.call_count == utils.WANDB_INIT_ATTEMPTS - 1
    logger.error.assert_called_once()


def test_slow_online_start_recovers_on_retry(tmp_path):
    # Job 3317059: the first contact with api.wandb.ai timed out.
    run, logger = make_run(), mock.Mock()
    with mock.patch.object(wandb, "init", side_effect=[TimeoutError("timed out"), run]), \
            mock.patch.object(utils.time, "sleep"):
        assert utils.initialize_wandb(make_args(), {}, tmp_path, logger) is run
    logger.warning.assert_called_once()
    logger.error.assert_not_called()
    assert json.loads((tmp_path / "wandb_run.json").read_text())["mode"] == "online"


def test_local_modes_do_not_retry(tmp_path):
    with mock.patch.object(wandb, "init", side_effect=RuntimeError("disk")) as initialize, \
            mock.patch.object(utils.time, "sleep") as sleep:
        with pytest.raises(RuntimeError):
            utils.initialize_wandb(make_args("offline"), {}, Path(tmp_path), mock.Mock())
    initialize.assert_called_once()
    sleep.assert_not_called()


def test_mode_mismatch_fails_and_closes_unexpected_run(tmp_path):
    run = make_run("offline")
    with mock.patch.object(wandb, "init", return_value=run):
        with pytest.raises(RuntimeError, match="W&B initialization failed"):
            utils.initialize_wandb(make_args("online"), {}, tmp_path, mock.Mock())
    run.finish.assert_called_once_with(exit_code=1)
