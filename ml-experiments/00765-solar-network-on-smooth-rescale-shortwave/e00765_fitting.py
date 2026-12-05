"""Helpers that experiment 745's solar and wind fit scripts share: stamps, GPU memory, and writes.

A fit file's stamp hashes the fit script, this module, the shared network code, and every input
file the fit reads, together with the fit's options; `e00765_common.claim` skips a fit only when
its table, its history, and a matching stamp exist, and refuses to overwrite a fit made by other
code or inputs.
"""

import hashlib
import json
import resource
from collections.abc import Iterable
from pathlib import Path

import e00765_common as paths
import polars as pl
import torch  # ty: ignore[unresolved-import]


def files_digest(*, files: Iterable[Path]) -> str:
    """Return the SHA-256 of the files' names and bytes, in sorted order."""
    digest = hashlib.sha256()
    for path in sorted(Path(f) for f in files):
        digest.update(path.name.encode())
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 24), b""):
                digest.update(block)
    return digest.hexdigest()


def gpu_peak_gb() -> float:
    """Return the process's peak GPU memory allocated by PyTorch, in GB (0 on the CPU)."""
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_reserved() / 1e9


def check_gpu_memory() -> float:
    """Return the peak GPU memory in GB, raising if it exceeds the manager's cap."""
    peak = gpu_peak_gb()
    if peak > paths.GPU_MEMORY_CAP_GB:
        msg = f"peak GPU memory {peak:.2f} GB exceeds the cap of {paths.GPU_MEMORY_CAP_GB} GB"
        raise RuntimeError(msg)
    return peak


def save_state(*, path: Path, payload: dict[str, object]) -> Path:
    """Save a network's state to a temporary file beside `path`; `write_fit` moves it into place.

    Args:
        path: The final path of the network state file.
        payload: The network's state dictionary and the settings that rebuild the network.

    Returns:
        The temporary file that holds the state.

    Raises:
        RefuseOverwriteError: When `path` already exists.
    """
    if path.exists():
        msg = f"{path} exists; a network state is never overwritten"
        raise paths.RefuseOverwriteError(msg)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    return tmp


def write_fit(
    *,
    path: Path,
    table: pl.DataFrame,
    history: dict[str, object],
    stamp: str,
    state_tmp: Path,
    state_path: Path,
) -> None:
    """Write a fit's history and table, move its network state into place, then write its stamp.

    The stamp goes last, so a crash leaves a table without a stamp, which `claim` refuses to
    overwrite until the owner removes it.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    history_tmp = path.with_suffix(".json.tmp")
    history_tmp.write_text(json.dumps(history))
    history_tmp.rename(path.with_suffix(".json"))
    table.write_parquet(path.with_suffix(".tmp"))
    path.with_suffix(".tmp").rename(path)
    if state_path.exists():
        msg = f"{state_path} exists; a network state is never overwritten"
        raise paths.RefuseOverwriteError(msg)
    state_tmp.rename(state_path)
    paths.write_stamp(path=path, stamp=stamp)


def peak_host_gb() -> float:
    """Return the process's peak resident memory in GB."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
