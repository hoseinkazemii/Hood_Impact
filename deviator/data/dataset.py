"""Scalers, the curve dataset and batching, shared by the hood and the benchmarks.

A loaded dataset is a dict of per-run lists (deviator.data.hood.load_hood_data,
deviator.data.benchmarks.load_benchmark_data):

    meshes       (N, 3) float32 node coordinates of the run's design, in mm
    loads        (runs, 2) float32 load location (hood: impact x, y; benchmarks: load point)
    times        (T,) output times of the run's curve (hood: seconds; benchmarks: progress 0-1)
    responses    (T,) the target curve (hood: acceleration in g; benchmarks: the main curve)
    samples      the run's sample number (its design and load slot, see the data modules)
    designs      the run's design ID
    source_runs  the run's name in the raw dataset

``collate`` flattens variable-size meshes and curves with the sample index of every row,
the input format of SharedNetwork.forward.

Side experiment (a baseline with --base-geometry true): once ``Scalers.fit_displacement`` has
set the base design, every sample also carries ``displacement``, each node's offset from the
same node of the base design. Without it (every main run) the samples are unchanged.
"""
from __future__ import annotations

from typing import Dict, List

import joblib
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset, Sampler

SCALERS_FILE = "scalers.joblib"


class Scalers:
    """Train-only standardization of the mesh coordinates, load location, time and response."""

    NAMES = ("mesh", "load", "time", "response")

    def __init__(self):
        self.mesh, self.load, self.time, self.response = (StandardScaler() for _ in self.NAMES)
        # Set by fit_displacement only: the base design's nodes (N, 3) and one length, both in mm.
        self.base_mesh = self.displacement_scale = None

    def fit(self, meshes, loads, times, responses):
        self.mesh.fit(np.concatenate(meshes, axis=0))
        self.load.fit(loads)
        self.time.fit(np.concatenate(times).reshape(-1, 1))
        self.response.fit(np.concatenate(responses).reshape(-1, 1))

    def fit_displacement(self, base_mesh, meshes) -> dict:
        """Add every node's displacement from the base design to the samples; returns its description.

        base_mesh: the base design's nodes; meshes: each training design's, with the same node
        rows. The displacement is divided by the RMS length over the training designs' moved nodes,
        as Deviator scales its edit tokens. Scalers loaded from a resumed run must agree with the data.
        """
        base_mesh = np.array(base_mesh, dtype=np.float32)
        total, moved = 0.0, 0
        for mesh in meshes:
            if np.shape(mesh) != base_mesh.shape:
                raise ValueError(f"A design has nodes {np.shape(mesh)} and the base design {base_mesh.shape}: the "
                                 "displacement needs the same node rows")
            squared = np.square(np.asarray(mesh, np.float64) - base_mesh).sum(axis=1)
            total, moved = total + float(squared.sum()), moved + int(np.count_nonzero(squared))
        if not moved:
            raise ValueError("The training designs move no node, so the displacement has no scale")
        scale = float(np.sqrt(total / moved))
        if self.base_mesh is not None and not (np.array_equal(self.base_mesh, base_mesh)
                                               and np.isclose(self.displacement_scale, scale, rtol=1e-9)):
            raise ValueError("The base design or the training designs differ from the resumed run's")
        self.base_mesh, self.displacement_scale = base_mesh, scale
        return {"input": "each node's displacement from the same node of the base design (3 channels)",
                "scale_mm": scale, "scale": "RMS length over the training designs' moved nodes"}

    def save(self, path):
        saved = {name: getattr(self, name) for name in self.NAMES}
        if self.base_mesh is not None:
            saved.update(base_mesh=self.base_mesh, displacement_scale=self.displacement_scale)
        joblib.dump(saved, path)

    @classmethod
    def load_from(cls, path):
        scalers, saved = cls(), joblib.load(path)
        for name in cls.NAMES:
            setattr(scalers, name, saved[name])
        scalers.base_mesh, scalers.displacement_scale = saved.get("base_mesh"), saved.get("displacement_scale")
        return scalers

    def transform_mesh(self, mesh: np.ndarray) -> np.ndarray:
        return self.mesh.transform(mesh)

    def transform_displacement(self, mesh: np.ndarray) -> np.ndarray:
        if mesh.shape != self.base_mesh.shape:
            raise ValueError(f"The displacement input needs the base design's node rows {self.base_mesh.shape}; "
                             f"this mesh has {mesh.shape}")
        return ((mesh - self.base_mesh) / self.displacement_scale).astype(np.float32)

    def transform_load(self, load: np.ndarray) -> np.ndarray:
        return self.load.transform(load.reshape(1, -1)).squeeze(0)

    def transform_time(self, time: np.ndarray) -> np.ndarray:
        return self.time.transform(time.reshape(-1, 1)).squeeze(1)

    def transform_response(self, response: np.ndarray) -> np.ndarray:
        return self.response.transform(response.reshape(-1, 1)).squeeze(1)

    def inverse_transform_response(self, response: np.ndarray) -> np.ndarray:
        return self.response.inverse_transform(response.reshape(-1, 1)).squeeze(1)


class CurveDataset(Dataset):
    """Raw runs, normalized on access with the scalers."""

    def __init__(self, meshes, loads, times, responses, samples, scalers):
        self.meshes = meshes
        self.loads = loads
        self.times = times
        self.responses = responses
        self.samples = samples
        self.scalers = scalers

    def __len__(self) -> int:
        return len(self.meshes)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        s = self.scalers
        item = {
            "mesh": torch.from_numpy(s.transform_mesh(self.meshes[idx])),
            "load": torch.from_numpy(s.transform_load(self.loads[idx])),
            "time": torch.from_numpy(s.transform_time(self.times[idx])),
            "response": torch.from_numpy(s.transform_response(self.responses[idx])),
        }
        if s.base_mesh is not None:
            item["displacement"] = torch.from_numpy(s.transform_displacement(self.meshes[idx]))
        return item


def subset(data, samples, scalers) -> CurveDataset:
    """The runs ``samples`` of a loaded dataset, in that order."""
    index_of = {sample: i for i, sample in enumerate(data["samples"])}
    rows = [index_of[sample] for sample in samples]
    return CurveDataset(
        meshes=[data["meshes"][i] for i in rows],
        loads=data["loads"][rows],
        times=[data["times"][i] for i in rows],
        responses=[data["responses"][i] for i in rows],
        samples=[data["samples"][i] for i in rows],
        scalers=scalers,
    )


def collate(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """Flatten variable-size meshes and curves, with the sample index of every row."""
    def membership(key):
        return torch.cat([torch.full((item[key].shape[0],), i, dtype=torch.long) for i, item in enumerate(batch)])

    flat = {
        "mesh": torch.cat([item["mesh"] for item in batch]),          # (total_nodes, 3)
        "mesh_batch": membership("mesh"),                             # (total_nodes,)
        "load": torch.stack([item["load"] for item in batch]),        # (batch_size, 2)
        "time": torch.cat([item["time"] for item in batch]),          # (total_times,)
        "time_batch": membership("time"),                             # (total_times,)
        "response": torch.cat([item["response"] for item in batch]),  # (total_times,)
        "batch_size": len(batch),
    }
    if "displacement" in batch[0]:
        flat["displacement"] = torch.cat([item["displacement"] for item in batch])  # (total_nodes, 3)
    return flat


class EpochSampler(Sampler):
    """``runs_per_epoch`` runs per epoch, read in order from an endless stream of seeded shuffles.

    Epoch e takes stream positions [e * k, (e + 1) * k); shuffle p is
    ``default_rng([seed, p]).permutation(n)``. Every run appears once per n positions, so a
    fixed number of epochs uses every run of a large training set, about equally often. The
    stream depends only on (seed, epoch), so a resumed run draws the same batches (Trainer calls
    set_epoch).
    """

    def __init__(self, size: int, runs_per_epoch: int, seed: int):
        if size < 1 or runs_per_epoch < 1:
            raise ValueError("EpochSampler needs at least one run and one run per epoch")
        self.size, self.runs_per_epoch, self.seed, self.epoch = int(size), int(runs_per_epoch), int(seed), 0

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.runs_per_epoch

    def __iter__(self):
        start, stop, runs = self.epoch * self.runs_per_epoch, (self.epoch + 1) * self.runs_per_epoch, []
        while start < stop:
            shuffle, offset = divmod(start, self.size)
            order = np.random.default_rng([self.seed, shuffle]).permutation(self.size)
            taken = order[offset:offset + stop - start]
            runs.extend(taken.tolist())
            start += len(taken)
        return iter(runs)


def make_loader(dataset, batch_size, shuffle=False, device=None, num_workers=0, sampler=None):
    """Batches of ``collate``. ``sampler`` (e.g. EpochSampler) replaces shuffle for training loaders."""
    training = shuffle or sampler is not None
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle if sampler is None else False, sampler=sampler,
                      collate_fn=collate,
                      pin_memory=training and device is not None and torch.device(device).type == "cuda",
                      num_workers=num_workers, persistent_workers=num_workers > 0)


def validate_data(data):
    """Catch malformed records before fitting scalers or launching training."""
    samples = data["samples"]
    if not samples:
        raise ValueError("No runs loaded; check the dataset paths")
    if len(set(samples)) != len(samples):
        raise ValueError("Sample numbers must be unique")
    for key in ("meshes", "loads", "times", "responses"):
        if len(data[key]) != len(samples):
            raise ValueError(f"{key} does not match the number of loaded runs")
    for i, sample in enumerate(samples):
        mesh, load = np.asarray(data["meshes"][i]), np.asarray(data["loads"][i])
        times, response = np.asarray(data["times"][i]), np.asarray(data["responses"][i])
        if mesh.ndim != 2 or mesh.shape[1] != 3 or not len(mesh):
            raise ValueError(f"Run {sample}: mesh must have shape (N, 3) with at least one node")
        if load.shape != (2,):
            raise ValueError(f"Run {sample}: the load location must have shape (2,)")
        if times.ndim != 1 or len(times) < 1 or response.shape != times.shape:
            raise ValueError(f"Run {sample}: times and response must be matching nonempty vectors")
        if not all(np.isfinite(array).all() for array in (mesh, load, times, response)):
            raise ValueError(f"Run {sample}: nonfinite mesh, load, time or response values")
        if np.any(np.diff(times) <= 0):
            raise ValueError(f"Run {sample}: times must be strictly increasing")
