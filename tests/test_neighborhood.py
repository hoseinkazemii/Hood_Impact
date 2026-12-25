"""Deviator's node encoder: kNN graphs in physical XYZ, neighborhood attention, and the graph cache."""

from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.preprocessing import StandardScaler

from deviator.models.neighborhood import (NeighborGraphCache, NeighborhoodAttentionBlock, device_neighbors,
                                          geometric_neighbors, prepare_model_neighbor_graphs)
from deviator.models.network import SharedNetwork

SEARCH = "deviator.models.neighborhood.geometric_neighbors"
NO_SEARCH = AssertionError("Unexpected kNN search")


@pytest.fixture(autouse=True)
def small_cpu_thread_pool():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def small_model(**kwargs):
    options = dict(width=16, num_heads=2, num_latents=4, latent_layers=1, temporal_layers=1, dropout=0,
                   neighborhood_layers=2, neighborhood_k=3, neighborhood_chunk_size=3)
    return SharedNetwork(**{**options, **kwargs})


# ------------------------------------------------------------------------------- kNN graphs
def test_neighbors_use_physical_xyz_and_handle_single_nodes_and_ties():
    # Standardized Euclidean distance would pick node 1; physical distance picks 2.
    normalized = torch.tensor([[0., 0, 0], [.1, 0, 0], [0, .9, 0], [0, 0, 2.]])
    neighbors = geometric_neighbors(normalized * torch.tensor([100., 1, 1]), 2)
    assert set(neighbors[0].tolist()) == {0, 2}
    assert geometric_neighbors(normalized[:1], 16).tolist() == [[0]]
    # A grid creates equidistant candidates exactly at the kNN boundary.
    points = torch.cartesian_prod(torch.arange(3.), torch.arange(3.), torch.arange(2.))
    permutation = torch.randperm(len(points))
    before = geometric_neighbors(points, 4)
    after = permutation[geometric_neighbors(points[permutation], 4)]
    torch.testing.assert_close(after, before[permutation])


def test_device_neighbors_match_the_tree_search_away_from_ties():
    torch.manual_seed(3)
    points = torch.randn(40, 3) * torch.tensor([10., 2., 1.])
    for count in (1, 5, 60):
        expected, actual = geometric_neighbors(points, count), device_neighbors(points, count, chunk_size=7)
        assert actual.shape == expected.shape == (40, min(count, 40))
        assert all(set(a) == set(b) for a, b in zip(actual.tolist(), expected.tolist()))
        assert (actual[:, 0] == torch.arange(40)).all()   # every node is its own nearest neighbour


# --------------------------------------------------------------------------- attention block
def test_local_block_reads_neighbors_and_not_unconnected_nodes():
    torch.manual_seed(10)
    block = NeighborhoodAttentionBlock(16, 2, 0, 3).eval()
    points = torch.tensor([[0., 0, 0], [1., 0, 0], [3., 0, 0], [100., 0, 0]])
    nodes = torch.randn(4, 16, requires_grad=True)
    output = block(nodes, points, geometric_neighbors(points, 2))
    output[0].square().sum().backward()
    assert nodes.grad[1].abs().sum() > 0
    assert nodes.grad[2:].abs().sum() == 0


def test_chunk_checkpointing_preserves_outputs_and_parameter_gradients():
    torch.manual_seed(11)
    chunked = NeighborhoodAttentionBlock(16, 2, 0, 3).train()
    full = NeighborhoodAttentionBlock(16, 2, 0, 100).train()
    full.load_state_dict(chunked.state_dict())
    points, nodes = torch.randn(12, 3), torch.randn(12, 16)
    neighbors = geometric_neighbors(points, 4)
    a, b = chunked(nodes, points, neighbors), full(nodes, points, neighbors)
    torch.testing.assert_close(a, b)
    a.square().mean().backward()
    b.square().mean().backward()
    for p, q in zip(chunked.parameters(), full.parameters()):
        assert p.grad is not None
        torch.testing.assert_close(p.grad, q.grad, atol=1e-7, rtol=2e-5)


# ------------------------------------------------------------------------- in the network
def test_model_is_node_order_invariant_isolates_meshes_and_backpropagates():
    torch.manual_seed(12)
    model = small_model().eval()
    mesh = torch.randn(17, 3)
    membership = torch.tensor([0] * 8 + [1] * 9)
    times = torch.tensor([-.8, 0, .8, -.5, .5])
    time_batch = torch.tensor([0, 0, 0, 1, 1])
    load = torch.randn(2, 2)
    expected = model(mesh, membership, load, times, time_batch)
    permutation = torch.randperm(len(mesh))
    actual = model(mesh[permutation], membership[permutation], load, times, time_batch)
    torch.testing.assert_close(expected, actual, atol=1e-6, rtol=1e-5)
    single = model(mesh[:8], membership[:8], load[:1], times[:3], time_batch[:3])
    torch.testing.assert_close(single, expected[:3], atol=1e-6, rtol=1e-5)
    model.train()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        model(mesh, membership, load, times, time_batch).float().square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize("options", [
    {"neighborhood_layers": -1}, {"neighborhood_layers": True}, {"neighborhood_k": 0},
    {"neighborhood_chunk_size": 0}, {"neighborhood_layers": 1, "node_encoder": "transolver"},
])
def test_invalid_neighborhood_configuration_fails(options):
    with pytest.raises(ValueError):
        SharedNetwork(**options)


def test_neighbor_graph_is_built_once_per_geometry_and_stays_out_of_the_checkpoint():
    model = small_model().eval()
    nodes = torch.randn(6, 16)
    structure = torch.tensor([[float(i), 0., 0.] for i in range(6)])
    with torch.no_grad():
        for _ in range(3):                          # three loads, one design
            model._encode_neighborhoods(structure, nodes)
    assert (model.neighbor_cache.misses, model.neighbor_cache.hits) == (1, 2)
    with torch.no_grad():                           # a second design must miss
        model._encode_neighborhoods(structure * 2.0, nodes)
    assert (model.neighbor_cache.misses, model.neighbor_cache.hits) == (2, 2)
    assert not [key for key in model.state_dict() if "neighbor_cache" in key]


def test_a_single_node_mesh_is_rejected():
    model = small_model().eval()
    with pytest.raises(ValueError, match="at least two nodes"):
        model._encode_neighborhoods(torch.randn(1, 3), torch.randn(1, 16))


# ------------------------------------------------------------------------------ graph cache
def test_cache_returns_the_true_graph_and_bounds_its_own_size():
    cache = NeighborGraphCache(capacity=2)
    points = [torch.randn(9, 3) for _ in range(3)]
    for mesh in points:
        torch.testing.assert_close(cache.neighbors(mesh, 3), geometric_neighbors(mesh, 3), atol=0, rtol=0)
    assert len(cache.entries) == 2 and cache.misses == 3
    # Distinct k on one mesh is a distinct graph, never a stale hit.
    fresh = NeighborGraphCache()
    torch.testing.assert_close(fresh.neighbors(points[0], 2), geometric_neighbors(points[0], 2), atol=0, rtol=0)
    torch.testing.assert_close(fresh.neighbors(points[0], 4), geometric_neighbors(points[0], 4), atol=0, rtol=0)
    assert fresh.misses == 2
    for bad in (0, True, 1.5):
        with pytest.raises(ValueError):
            NeighborGraphCache(capacity=bad)
    with pytest.raises(ValueError, match="device_knn"):
        NeighborGraphCache(directory="graphs", device_knn=True)
    with pytest.raises(ValueError):
        fresh.neighbors(points[0], 0)


def test_device_knn_cache_keeps_graphs_in_memory_only():
    points = torch.randn(15, 3)
    cache = NeighborGraphCache(device_knn=True)
    first = cache.neighbors(points, 4)
    assert cache.neighbors(points, 4) is first
    assert (cache.builds, cache.hits, cache.writes) == (1, 1, 0) and cache.path_for(points, 4) is None


def test_fresh_process_reuses_saved_lists_without_running_search(tmp_path):
    points = torch.randn(23, 3)
    first = NeighborGraphCache(directory=tmp_path)
    expected = first.neighbors(points, 7)
    assert first.builds == first.writes == 1
    assert expected.dtype == torch.long
    with np.load(first.path_for(points, 7), allow_pickle=False) as saved:
        assert saved["neighbors"].dtype == np.int32
    second = NeighborGraphCache(directory=tmp_path)
    with mock.patch(SEARCH, side_effect=NO_SEARCH):
        actual = second.neighbors(points, 7)
        again = second.neighbors(points, 7)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert actual is again
    assert second.builds == 0 and second.disk_hits == 1 and second.hits == 1


def test_geometry_order_and_k_have_distinct_files(tmp_path):
    torch.manual_seed(2)
    points = torch.randn(17, 3)
    variants = [(points, 5), (points * torch.tensor([1., 1., 2.]), 5), (points.flip(0), 5), (points, 8)]
    cache = NeighborGraphCache(directory=tmp_path)
    for geometry, count in variants:
        actual = cache.neighbors(geometry, count)
        torch.testing.assert_close(actual, geometric_neighbors(geometry, count), atol=0, rtol=0)
    assert len(list(tmp_path.glob("*.npz"))) == 4 and cache.builds == 4


@pytest.mark.parametrize("damage", ["truncated", "wrong_format", "out_of_range", "checksum"])
def test_corrupt_graph_is_rebuilt_instead_of_used(tmp_path, damage):
    points = torch.randn(13, 3)
    cache = NeighborGraphCache(directory=tmp_path)
    expected = cache.neighbors(points, 4)
    path = cache.path_for(points, 4)
    if damage == "truncated":
        path.write_bytes(b"incomplete")
    elif damage == "wrong_format":
        with path.open("wb") as file:
            np.save(file, np.arange(5))
    else:
        with np.load(path, allow_pickle=False) as saved:
            payload = {key: saved[key] for key in saved.files}
        first = int(payload["neighbors"][0, 0])
        payload["neighbors"][0, 0] = len(points) if damage == "out_of_range" else (first + 1) % len(points)
        np.savez(path, **payload)
    second = NeighborGraphCache(directory=tmp_path)
    actual = second.neighbors(points, 4)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert second.invalid_files == second.builds == second.writes == 1
    assert not list(tmp_path.glob("*.tmp"))


def test_registration_uses_raw_graph_and_keeps_a_snapshot_of_raw_xyz(tmp_path):
    raw = torch.randn(12, 3)
    original = raw.clone()
    runtime = raw + 100.
    cache = NeighborGraphCache(directory=tmp_path)
    cache.neighbors(runtime, 4)
    cache.register_geometry(raw, runtime, 4)
    assert cache.path_for(original, 4).is_file()
    raw.add_(5.)  # The caller is free to reuse or modify its input array.
    cache.entries.clear()
    with mock.patch(SEARCH, side_effect=NO_SEARCH):
        restored = cache.register_geometry(original, runtime, 4)
    torch.testing.assert_close(restored, geometric_neighbors(original, 4), atol=0, rtol=0)
    with pytest.raises(ValueError, match="same runtime coordinates"):
        cache.register_geometry(original * 2.0, runtime, 4)


def test_disk_reload_after_memory_eviction_does_not_repeat_search(tmp_path):
    meshes = [torch.randn(9, 3), torch.randn(11, 3)]
    cache = NeighborGraphCache(capacity=1, directory=tmp_path)
    expected = cache.neighbors(meshes[0], 3)
    cache.neighbors(meshes[1], 3)
    with mock.patch(SEARCH, side_effect=NO_SEARCH):
        torch.testing.assert_close(cache.neighbors(meshes[0], 3), expected, atol=0, rtol=0)
    assert cache.builds == 2 and cache.disk_hits == 1 and len(cache.entries) == 1


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_raw_geometry_reuses_graph_across_scalers(tmp_path, device):
    torch.manual_seed(8)
    structure = (torch.randn(19, 3) * torch.tensor([100., 20., 5.]) + torch.tensor([1000., -50., 800.])).numpy()
    first = NeighborGraphCache(directory=tmp_path)
    expected = first.neighbors(torch.from_numpy(structure), 6)
    # Every load on a design shares one mesh, hence one graph.
    meshes = [structure, structure.copy()]
    for statistics in ([structure], [structure, structure + [100., 15., 2.]]):
        scaler = StandardScaler().fit(np.concatenate(statistics))
        model = small_model(neighborhood_k=6, neighborhood_chunk_size=1024).to(device)
        model.set_scalers(scaler.mean_, scaler.scale_, 0.0, 1.0)
        scalers = SimpleNamespace(transform_mesh=scaler.transform)
        with mock.patch(SEARCH, side_effect=NO_SEARCH):
            report = prepare_model_neighbor_graphs(model, scalers, meshes, tmp_path)
            for mesh in meshes:
                normalized = torch.as_tensor(scaler.transform(mesh), dtype=torch.float32, device=device)
                coordinates = normalized * model.mesh_scale
                torch.testing.assert_close(model.neighbor_cache.neighbors(coordinates, 6).cpu(), expected,
                                           atol=0, rtol=0)
                nodes = torch.randn(len(mesh), 16, device=device, requires_grad=True)
                output = model._encode_neighborhoods(normalized, nodes)
                output.square().mean().backward()
                assert nodes.grad is not None and torch.isfinite(nodes.grad).all()
                assert all(p.grad is not None and torch.isfinite(p.grad).all()
                           for p in model.neighborhood_blocks.parameters())
        assert report["unique_geometries"] == report["loaded_from_disk"] == 1
        assert report["built"] == 0
        assert not any("neighbor_cache" in key for key in model.state_dict())
    assert len(list(tmp_path.glob("*.npz"))) == 1
    assert prepare_model_neighbor_graphs(small_model(neighborhood_layers=0), None, meshes, tmp_path) is None


def test_trained_run_reloads_its_neighbor_graphs_without_a_new_search(tmp_path):
    from toy_data import impact, mesh, training_args, write_dataset
    from deviator.inference import Predictor
    from deviator.utils import read_json
    from train_hood import main

    root = write_dataset(tmp_path / "data")
    run, graphs = tmp_path / "run", tmp_path / "graphs"
    main(training_args(root, run, "--epochs", "2", "--neighbor-cache-dir", str(graphs)))
    saved = read_json(run / "config.json")
    assert saved["training"]["batch_sampling"] == "shuffle"
    assert saved["architecture"]["kwargs"]["neighborhood_layers"] == 2
    # N1-N4: one graph per design, shared by all of its loads.
    assert saved["neighbor_graph_cache"]["unique_geometries"] == saved["neighbor_graph_cache"]["built"] == 4
    history = read_json(run / "training_history.json")
    assert len(history["train_losses"]) == len(history["val_losses"]) == 2
    predictor = Predictor.from_run(run, neighbor_cache_dir=graphs)
    exported = pd.read_csv(run / "test_acceleration_histories.csv")
    with mock.patch(SEARCH, side_effect=NO_SEARCH):
        for location in (1, 2):
            predicted = predictor.predict(mesh(4), impact(location))
            np.testing.assert_allclose(predicted, exported.loc[exported["sample"] == 142 * 4 + location,
                                                               "acceleration_pred_g"], atol=3e-5, rtol=3e-5)
    assert predictor.model.neighbor_cache.builds == 0
    assert predictor.model.neighbor_cache.disk_hits == 1
