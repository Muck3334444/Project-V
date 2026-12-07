"""Run the FATE standalone SecureBoost worker behind a file boundary."""

import os
import signal
import subprocess
import sys
from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from ..artifacts import read_json, write_json
from ..views import align_party_blocks, raw_party_blocks
from .sklearn import local_preparation


WORKER = Path(__file__).with_name("fate_worker.py").resolve()
FATE_VERSION = "2.2.0"


def runtime_interpreter():
    configured = os.environ.get("PROJECT_V_FATE_PYTHON")
    if configured:
        path = Path(configured)
        if not path.is_absolute() or not path.is_file():
            raise ValueError("PROJECT_V_FATE_PYTHON must point to an existing absolute Python executable")
        return str(path)
    try:
        version("pyfate")
    except PackageNotFoundError:
        return None
    return sys.executable


@lru_cache(maxsize=4)
def probe(interpreter, lmdb_limit):
    try:
        with TemporaryDirectory(prefix="project-v-fate-") as directory:
            result = subprocess.run([interpreter, "-P", str(WORKER), "--project-v-probe"], cwd=directory,
                                    capture_output=True, encoding="utf-8", errors="replace", timeout=60, check=True,
                                    env={**os.environ, "PYTHONIOENCODING": "utf-8",
                                         **({"PROJECT_V_FATE_LMDB_MAP_BYTES": lmdb_limit} if lmdb_limit else {})})
        backend = result.stdout.strip().splitlines()[-1]
    except subprocess.CalledProcessError as exc:
        lines = (exc.stderr or exc.stdout or "").strip().splitlines()
        raise ValueError(f"FATE SecureBoost backend probe failed for {interpreter}\n"
                         + "\n".join(lines[-8:])) from exc
    except (OSError, subprocess.SubprocessError, IndexError) as exc:
        raise ValueError(f"FATE SecureBoost backend probe failed for {interpreter}") from exc
    if not backend.startswith(f"pyfate/{FATE_VERSION} "):
        raise ValueError(f"FATE SecureBoost requires pyfate=={FATE_VERSION}. Found {backend}")
    return backend


def configured_runtime_identity():
    interpreter = runtime_interpreter()
    return probe(interpreter, os.environ.get("PROJECT_V_FATE_LMDB_MAP_BYTES")) if interpreter is not None else None


def require_runtime():
    identity = configured_runtime_identity()
    if identity is None:
        raise ValueError(f"SecureBoost requires pyfate=={FATE_VERSION}. Set PROJECT_V_FATE_PYTHON "
                         "to a Python executable in a compatible FATE environment.")
    return identity


def run_worker(directory, operation, parameters):
    write_json(directory / "request.json", {"operation": operation, "parameters": parameters})
    command = [runtime_interpreter(), "-P", str(WORKER), "--parties", "guest:9999", "host:10000",
               "--log_level", "WARNING", "--data_dir", str(directory / "fate-data")]
    with (directory / "worker.log").open("w", encoding="utf-8") as log:
        with subprocess.Popen(command, cwd=directory, stdout=log, stderr=subprocess.STDOUT,
                              env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                              creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
                              start_new_session=os.name == "posix") as process:
            try:
                code = process.wait(timeout=900)
            except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
                if os.name == "posix":
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                else:
                    process.kill()
                if isinstance(exc, KeyboardInterrupt):
                    raise
                raise ValueError(f"FATE SecureBoost {operation} exceeded 900 seconds") from exc
    if code:
        lines = (directory / "worker.log").read_text(encoding="utf-8", errors="replace").splitlines()
        trace = next((i for i, line in enumerate(lines) if line.startswith("Traceback (")), None)
        if trace is not None:
            end = next((i for i in range(trace + 1, len(lines))
                        if lines[i] and not lines[i][0].isspace()), len(lines) - 1)
            detail = "\n".join(lines[max(trace, end - 16):end + 1])
        else:
            detail = "\n".join(lines[-12:])
        raise ValueError(f"FATE SecureBoost {operation} exited with status {code}\n{detail}")


def stage_blocks(directory, blocks, holder, labels=None):
    for party, block in blocks.items():
        role = "guest" if party == holder else "host"
        table = block.copy()
        table.columns = [f"x{i}" for i in range(len(table.columns))]
        table.insert(0, "row_id", np.arange(len(table)))
        if labels is not None and role == "guest":
            table["target"] = labels.to_numpy()
        table.to_csv(directory / f"{role}.csv", index=False)


def read_scores(directory, index, classes):
    scores = pd.read_csv(directory / "scores.csv", dtype={"row_id": "int64"})
    if list(scores.columns) != ["row_id", "predict_score"]:
        raise ValueError("Unexpected SecureBoost score columns")
    scores = scores.set_index("row_id")
    if not scores.index.is_unique or set(scores.index) != set(range(len(index))):
        raise ValueError("SecureBoost predictions do not match the input rows")
    positive = scores.loc[list(range(len(index))), "predict_score"].to_numpy(dtype=float)
    if not np.isfinite(positive).all() or ((positive < 0) | (positive > 1)).any():
        raise ValueError("SecureBoost returned invalid probabilities")
    return pd.DataFrame({classes[0]: 1 - positive, classes[1]: positive}, index=index)


@dataclass
class SecureBoostModel:
    mapping: object
    transforms: dict
    classes: tuple
    models: dict
    runtime: str

    def predict_raw(self, features):
        return self.predict_blocks(raw_party_blocks(features, self.mapping))

    def predict_blocks(self, raw_blocks):
        if require_runtime() != self.runtime:
            raise ValueError("SecureBoost model requires the original FATE runtime version")
        ids = next(iter(raw_blocks.values())).index if raw_blocks else []
        if not len(ids) or pd.Index(ids).hasnans:
            raise ValueError("Expected nonempty sample IDs")
        aligned = align_party_blocks(raw_blocks, self.mapping, ids, raw=True)
        prepared = {party: self.transforms[party].transform(block) for party, block in aligned.items()}
        with TemporaryDirectory(prefix="project-v-fate-", ignore_cleanup_errors=True) as temp:
            directory = Path(temp)
            stage_blocks(directory, prepared, self.mapping.spec.label_holder)
            for role, model in self.models.items():
                write_json(directory / f"{role}-model.json", model)
            run_worker(directory, "predict", {})
            return read_scores(directory, ids, self.classes)


def fit_secureboost(spec, blocks, labels, classes, mapping, preparation):
    runtime = require_runtime()
    if len(classes) != 2 or len(blocks) != 2 or set(labels) != set(classes) or labels.index.hasnans:
        raise ValueError("FATE SecureBoost requires two parties, two observed classes and valid fit IDs")
    aligned = align_party_blocks(blocks, mapping, labels.index)
    transforms = {party: local_preparation(preparation, frame.columns) for party, frame in aligned.items()}
    with TemporaryDirectory(prefix="project-v-fate-", ignore_cleanup_errors=True) as temp:
        directory = Path(temp)
        stage_blocks(directory, aligned, mapping.spec.label_holder, (labels == classes[1]).astype(int))
        run_worker(directory, "fit", spec.parameters)
        models = {role: read_json(directory / f"{role}-model.json") for role in ("guest", "host")}
    return SecureBoostModel(mapping, transforms, classes, models, runtime)
