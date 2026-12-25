"""The shared network (deviator.models.network.SharedNetwork): batching, inputs, load path, Fourier time."""
import math
from unittest import mock

import numpy as np
import pytest
import torch

from deviator.models.network import SharedNetwork


@pytest.fixture(autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def small_model(**options):
    settings = dict(width=16, num_heads=2, num_latents=4, latent_layers=1, temporal_layers=1, dropout=0.0)
    return SharedNetwork(**{**settings, **options})


def set_time_scaler(model, mean, scale):
    model.set_scalers(np.zeros(3, np.float32), np.ones(3, np.float32), mean, scale)


# ------------------------------------------------------------------ batching and inputs
class Batch:
    def __init__(self):
        torch.manual_seed(38)
        self.model = small_model(neighborhood_layers=0).eval()
        self.mesh = torch.randn(15, 3)
        self.mesh_batch = torch.tensor([0] * 6 + [1] * 9)
        self.load = torch.tensor([[0.15, -0.4], [-0.7, 0.3]])
        self.time = torch.tensor([-1.0, -0.6, -0.1, 0.4, 0.9, -0.8, 0.0, 0.8])
        self.time_batch = torch.tensor([0] * 5 + [1] * 3)

    def forward(self, **overrides):
        arguments = dict(mesh=self.mesh, mesh_batch=self.mesh_batch, load=self.load, time=self.time,
                         time_batch=self.time_batch, batch_size=2)
        arguments.update(overrides)
        return self.model(**arguments)


@pytest.fixture
def batch():
    return Batch()


def test_mesh_node_order_does_not_change_history(batch):
    permutation = torch.tensor([9, 2, 12, 0, 6, 14, 4, 7, 11, 1, 10, 5, 13, 3, 8])
    with torch.no_grad():
        expected = batch.forward()
        actual = batch.forward(mesh=batch.mesh[permutation], mesh_batch=batch.mesh_batch[permutation])
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)


def test_variable_meshes_and_histories_remain_isolated_and_keep_input_order(batch):
    node_order = torch.tensor([7, 0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14])
    time_order = torch.tensor([6, 3, 0, 5, 2, 7, 4, 1])
    with torch.no_grad():
        expected = []
        for sample in range(2):
            nodes = batch.mesh[batch.mesh_batch == sample]
            times = batch.time[batch.time_batch == sample]
            expected.append(batch.model(nodes, torch.zeros(len(nodes), dtype=torch.long),
                                        batch.load[sample:sample + 1], times,
                                        torch.zeros(len(times), dtype=torch.long), batch_size=1))
        actual = batch.forward(mesh=batch.mesh[node_order], mesh_batch=batch.mesh_batch[node_order],
                               time=batch.time[time_order], time_batch=batch.time_batch[time_order])
        inferred_batch_size = batch.forward(batch_size=None)
    expected = torch.cat(expected)
    assert actual.shape == batch.time.shape and torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected[time_order], atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(inferred_batch_size, expected, atol=2e-6, rtol=2e-5)


def test_geometry_and_load_both_change_predictions_and_receive_gradients(batch):
    with torch.no_grad():
        changed_geometry = batch.mesh.clone()
        changed_geometry[:6, 2] += torch.linspace(0.25, 1.25, 6)
        changed_load = batch.load.clone()
        changed_load[0] += torch.tensor([0.6, -0.5])
        # FiLM starts at identity; give it weights so the load reaches the output.
        batch.model.load_film.affine.weight.normal_(0, 0.1)
        reference = batch.forward()
        geometry_prediction = batch.forward(mesh=changed_geometry)
        load_prediction = batch.forward(load=changed_load)
    assert (geometry_prediction[:5] - reference[:5]).abs().max() > 1e-7
    assert (load_prediction[:5] - reference[:5]).abs().max() > 1e-7
    torch.testing.assert_close(geometry_prediction[5:], reference[5:], atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(load_prediction[5:], reference[5:], atol=2e-6, rtol=2e-5)

    mesh = batch.mesh.clone().requires_grad_()
    load = batch.load.clone().requires_grad_()
    prediction = batch.forward(mesh=mesh, load=load)
    (prediction * torch.linspace(0.5, 1.5, len(prediction))).square().mean().backward()
    for inputs in (mesh, load):
        assert inputs.grad is not None and torch.isfinite(inputs.grad).all() and inputs.grad.abs().sum() > 0
    gradients = [p.grad for p in batch.model.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)
    assert sum(g.abs().sum().item() for g in gradients) > 0


def test_set_scalers_copies_and_checks_the_training_scalers(batch):
    model = batch.model
    assert model.node_embedding[0].in_features == 3  # nodes are embedded from XYZ only
    model.set_scalers(np.array([100.0, -30.0, 500.0]), np.array([10.0, 5.0, 20.0]), 0.012, 0.007)
    torch.testing.assert_close(model.mesh_mean, torch.tensor([100.0, -30.0, 500.0]))
    torch.testing.assert_close(model.mesh_scale, torch.tensor([10.0, 5.0, 20.0]))
    assert math.isclose(float(model.time_mean), 0.012, rel_tol=1e-6)
    assert math.isclose(float(model.time_scale), 0.007, rel_tol=1e-6)
    for mean, scale in ((np.zeros(2), np.ones(3)), (np.zeros(3), np.zeros(3)), (np.full(3, np.nan), np.ones(3))):
        with pytest.raises(ValueError):
            model.set_scalers(mean, scale, 0.0, 1.0)


def test_cpu_autocast_forward_and_backward_are_finite(batch):
    batch.model.train()
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        prediction = batch.forward()
        loss = prediction.float().square().mean()
    assert prediction.shape == batch.time.shape and torch.isfinite(prediction).all()
    loss.backward()
    gradients = [p.grad for p in batch.model.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)
    assert sum(g.abs().sum().item() for g in gradients) > 0


@pytest.mark.parametrize("case", ["empty mesh", "missing mesh sample", "empty time", "missing time sample"])
def test_rejects_empty_meshes_and_missing_samples(batch, case):
    overrides = {
        "empty mesh": dict(mesh=batch.mesh[:0], mesh_batch=batch.mesh_batch[:0]),
        "missing mesh sample": dict(mesh=batch.mesh[:6], mesh_batch=batch.mesh_batch[:6]),
        "empty time": dict(time=batch.time[:0], time_batch=batch.time_batch[:0]),
        "missing time sample": dict(time=batch.time[:5], time_batch=batch.time_batch[:5]),
    }[case]
    with pytest.raises(ValueError, match=r"\S"):
        batch.forward(**overrides)


def test_rejects_wrong_shapes_and_invalid_memberships(batch):
    cases = [
        dict(mesh=batch.mesh[:, :2]), dict(mesh=batch.mesh.unsqueeze(0)), dict(load=torch.zeros(2, 3)),
        dict(load=batch.load[0]), dict(time=batch.time[:, None]), dict(mesh_batch=batch.mesh_batch[:-1]),
        dict(time_batch=batch.time_batch[:-1]), dict(mesh_batch=batch.mesh_batch.float()),
        dict(time_batch=batch.time_batch.float()), dict(mesh_batch=torch.full_like(batch.mesh_batch, -1)),
        dict(time_batch=torch.full_like(batch.time_batch, 2)), dict(batch_size=3), dict(batch_size=0),
    ]
    for overrides in cases:
        with pytest.raises(ValueError, match=r"\S"):
            batch.forward(**overrides)


def test_rejects_nonfinite_inputs(batch):
    for field, original in (("mesh", batch.mesh), ("load", batch.load), ("time", batch.time)):
        for invalid in (float("nan"), float("inf")):
            value = original.clone()
            value.reshape(-1)[0] = invalid
            with pytest.raises(ValueError, match=r"\S"):
                batch.forward(**{field: value})


# ------------------------------------------------------------------ the load path
def film_model():
    torch.manual_seed(31)
    return small_model(num_latents=6, temporal_layers=2, neighborhood_layers=2, neighborhood_k=3).eval()


def predict(model, mesh, load):
    times = torch.tensor([-0.8, -0.1, 0.7])
    return model(mesh, torch.zeros(len(mesh), dtype=torch.long), load[None], times, torch.zeros(3, dtype=torch.long))


def test_load_reaches_the_output_only_through_the_node_values():
    """With node values zeroed, no geometry-free path may carry the load."""
    loads = (torch.tensor([-0.5, 0.2]), torch.tensor([0.7, -0.8]))
    mesh = torch.randn(14, 3)
    model = film_model()
    with torch.no_grad():
        model.load_film.affine.weight.normal_(0, 0.1)
    assert not torch.allclose(predict(model, mesh, loads[0]), predict(model, mesh, loads[1]))
    with torch.no_grad():
        model.mesh_key_value.weight[16:].zero_()
        model.mesh_key_value.bias[16:].zero_()
    torch.testing.assert_close(predict(model, mesh, loads[0]), predict(model, mesh, loads[1]), atol=0, rtol=0)


def test_fixed_mesh_memory_removes_every_direct_load_path_to_the_decoder():
    model = film_model()
    mesh = torch.randn(14, 3)
    with mock.patch.object(model, "_encode_mesh", return_value=torch.randn(6, 16)):
        outputs = [predict(model, mesh, load) for load in (torch.tensor([-0.5, 0.2]), torch.tensor([0.7, -0.8]))]
    torch.testing.assert_close(outputs[0], outputs[1], atol=0, rtol=0)


def test_film_starts_at_identity_and_the_loss_trains_scale_and_shift():
    model = film_model()
    normalized = model.query_norm(model.latent_queries)
    condition = model.load_embedding(torch.tensor([0.3, -0.2]))
    torch.testing.assert_close(model.load_film(normalized, condition), normalized)
    mesh, times = torch.randn(14, 3), torch.tensor([-0.8, -0.1, 0.7])
    prediction = model(mesh, torch.zeros(14, dtype=torch.long), torch.tensor([[0.3, -0.2]]), times,
                       torch.zeros(3, dtype=torch.long))
    prediction.square().mean().backward()
    gradient = model.load_film.affine.weight.grad
    assert torch.isfinite(gradient).all() and gradient[:16].abs().sum() > 0 and gradient[16:].abs().sum() > 0


# ------------------------------------------------------------------ Fourier time features
@pytest.mark.parametrize("stride", [16, 4, 1])
def test_fourier_features_match_physical_sine_cosine_on_sampled_grids(stride):
    model = small_model()
    times = torch.linspace(0, 0.025, 1000)[::stride]
    mean, scale = float(times.mean()), float(times.std(correction=0))
    set_time_scaler(model, mean, scale)
    features = model.time_features((times - mean) / scale)
    frequencies = torch.tensor([20.0, 40.0, 80.0, 160.0, 320.0, 640.0])
    phase = times[:, None] * (2 * math.pi * frequencies)
    expected = torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(-2)
    assert features.shape == (len(times), 12)
    torch.testing.assert_close(model.time_frequencies_hz, frequencies)
    torch.testing.assert_close(features, expected, atol=2e-5, rtol=0)
    # Every consecutive pair is a point on the unit circle.
    torch.testing.assert_close(features.reshape(len(times), 6, 2).square().sum(-1), torch.ones(len(times), 6))
    torch.testing.assert_close(features[0], torch.tensor([0.0, 1.0] * 6), atol=3e-6, rtol=0)
    assert model.time_embedding[0].in_features == 12


def test_physical_phases_are_independent_of_the_choice_of_time_scaler():
    times = torch.tensor([0.0, 0.004, 0.008, 0.015, 0.024])
    a, b = small_model(), small_model()
    set_time_scaler(a, 0.012, 0.007)
    set_time_scaler(b, 0.021, 0.003)
    torch.testing.assert_close(a.time_features((times - 0.012) / 0.007), b.time_features((times - 0.021) / 0.003),
                               atol=2e-5, rtol=0)


def test_feature_derivative_includes_the_physical_time_scale():
    model = small_model(fourier_num_frequencies=1, fourier_min_frequency_hz=40.0, fourier_max_frequency_hz=40.0)
    set_time_scaler(model, 0.00625, 0.007)
    normalized = torch.tensor([0.0], requires_grad=True)
    # At t = 6.25 ms the 40 Hz phase is pi/2: d cos / ds = -2 pi 40 time_scale.
    derivative = torch.autograd.grad(model.time_features(normalized)[0, 1], normalized)[0]
    torch.testing.assert_close(derivative, torch.tensor([-2 * math.pi * 40 * 0.007]))


@pytest.mark.parametrize("options", [
    {"fourier_num_frequencies": 0}, {"fourier_num_frequencies": True}, {"fourier_min_frequency_hz": 0},
    {"fourier_min_frequency_hz": float("nan")}, {"fourier_max_frequency_hz": float("inf")},
    {"fourier_max_frequency_hz": 10}, {"fourier_num_frequencies": 1},
])
def test_invalid_fourier_settings_are_rejected(options):
    with pytest.raises(ValueError):
        small_model(**options)


@pytest.mark.parametrize("mean,scale", [(float("nan"), 1), (0, 0), (0, -1), (0, float("inf"))])
def test_invalid_time_scaler_is_rejected(mean, scale):
    with pytest.raises(ValueError):
        set_time_scaler(small_model(), mean, scale)


def test_custom_frequency_band_and_scaler_survive_strict_state_reload():
    options = dict(fourier_num_frequencies=3, fourier_min_frequency_hz=25.0, fourier_max_frequency_hz=400.0)
    original = small_model(**options).eval()
    set_time_scaler(original, 0.0124, 0.0073)
    restored = small_model(**options).eval()
    restored.load_state_dict(original.state_dict(), strict=True)
    torch.testing.assert_close(restored.time_frequencies_hz, torch.tensor([25.0, 100.0, 400.0]))
    times = torch.linspace(-1.7, 1.7, 63)
    torch.testing.assert_close(original.time_features(times), restored.time_features(times), atol=0, rtol=0)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
@pytest.mark.parametrize("stride", [16, 4])
def test_fourier_channels_and_decoder_receive_finite_training_gradients(device, stride):
    torch.manual_seed(4)
    model = small_model(neighborhood_layers=2, neighborhood_k=4).to(device).train()
    times = torch.linspace(0, 0.025, 1000, device=device)[::stride]
    mean, scale = float(times.mean()), float(times.std(correction=0))
    set_time_scaler(model, mean, scale)
    prediction = model(torch.randn(10, 3, device=device), torch.zeros(10, dtype=torch.long, device=device),
                       torch.tensor([[0.1, 0.2]], device=device), (times - mean) / scale,
                       torch.zeros(len(times), dtype=torch.long, device=device))
    (prediction - torch.sin(2 * math.pi * 320 * times)).square().mean().backward()
    assert prediction.shape == (len(times),) and torch.isfinite(prediction).all()
    weights = model.time_embedding[0].weight
    assert torch.isfinite(weights.grad).all()
    assert torch.all(weights.grad.abs().sum(0) > 0)  # every sine/cosine input is trainable downstream
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
