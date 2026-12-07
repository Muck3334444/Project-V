"""Standalone entry point executed inside the FATE Python environment."""

import json
import os
import platform
import sys
import traceback
from importlib.metadata import version
from pathlib import Path


MIB = 1024**2
WINDOWS_LMDB_MAX_BYTES = 256 * MIB


def windows_map_size():
    setting = os.environ.get("PROJECT_V_FATE_LMDB_MAP_BYTES", str(8 * MIB))
    error = f"PROJECT_V_FATE_LMDB_MAP_BYTES must be an integer from {MIB} to {WINDOWS_LMDB_MAX_BYTES}"
    try:
        value = int(setting)
    except ValueError as exc:
        raise ValueError(error) from exc
    if not MIB <= value <= WINDOWS_LMDB_MAX_BYTES:
        raise ValueError(error)
    return value


class WindowsStandaloneLmdb:
    def __init__(self, module):
        self.module = module
        self.limit = windows_map_size()
        self.data_dir = (Path.cwd() / "fate-data").resolve()

    def __getattr__(self, name):
        return getattr(self.module, name)

    def open(self, path, **kwargs):
        if not Path(path).resolve().is_relative_to(self.data_dir):
            raise ValueError(f"FATE LMDB path must be inside {self.data_dir}: {path}")
        # FATE 2.2.0 hard-codes 10 GiB. LMDB expands writable files to map_size on Windows.
        kwargs["map_size"] = min(kwargs.get("map_size", self.limit), self.limit)
        return self.module.open(path, **kwargs)


class WindowsStandaloneOS:
    def __getattr__(self, name):
        return getattr(os, name)

    def kill(self, pid, signal):
        if signal != 0:
            return os.kill(pid, signal)
        # FATE uses the POSIX liveness probe, which terminates the process on Windows.
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        kernel.WaitForSingleObject.restype = wintypes.DWORD
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = kernel.OpenProcess(0x00100000, False, pid)
        if not handle:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            status = kernel.WaitForSingleObject(handle, 0)
            if status == 0:
                raise ProcessLookupError(pid)
            if status != 0x102:
                raise ctypes.WinError(ctypes.get_last_error())
        finally:
            kernel.CloseHandle(handle)


def run_windows_partition(task, process_info, log_level):
    try:
        return process_info.partition_id, task(process_info), None
    except Exception as exc:
        traceback.print_exc()
        return process_info.partition_id, None, exc


if os.name == "nt":
    # Windows spawn imports this file in every FATE subprocess.
    from fate.arch.computing.backends.standalone import _standalone

    _standalone.lmdb = WindowsStandaloneLmdb(_standalone.lmdb)
    _standalone.os = WindowsStandaloneOS()
    _standalone.BasicProcessPool._process_wrapper = staticmethod(run_windows_partition)


def probe_windows_storage():
    database = Path.cwd() / "fate-data" / "probe"
    with _standalone._open_env(database, write=True) as environment:
        with environment.begin(write=True) as transaction:
            transaction.put(b"probe", b"ok")
    limit = windows_map_size()
    if (database / "data.mdb").stat().st_size > limit:
        raise RuntimeError(f"FATE LMDB exceeded its configured limit of {limit} bytes")
    return f" LMDB/{limit} Partitions/1"


def configure_pandas_federation():
    import pandas as pd
    from pandas.core.indexes.base import Index
    from pandas.core.series import Series

    # Pandas 3 emits public module names for the same classes. Serialize them with
    # the legacy names understood by FATE 2.2.0's restricted deserializer.
    if pd.Index.__module__ == "pandas":
        pd.options.future.infer_string = False
        configure_binary_loss()
    for public, legacy, module in ((pd.Index, Index, "pandas.core.indexes.base"),
                                   (pd.Series, Series, "pandas.core.series")):
        if public is legacy and public.__module__ == "pandas":
            public.__module__ = module


def configure_binary_loss():
    import numpy as np
    from fate.arch.dataframe import DataFrame
    from fate.ml.ensemble.learner.decision_tree.tree_core.loss import BCELoss

    def row_loss(row):
        label, score = row.iloc[:2]
        return -(label * np.log(score) + (1 - label) * np.log(1 - score))

    def compute_loss(label, prediction):
        # FATE 2.2.0 indexes the row by position even though it has named columns.
        combined = DataFrame.hstack([label, prediction])
        combined["loss"] = combined.apply_row(row_loss, with_label=True)
        return combined["loss"].fillna(1)["loss"].sum() / len(label)

    BCELoss.compute_loss = staticmethod(compute_loss)


# Apply the same defaults in the role processes and their spawned table workers.
configure_pandas_federation()


def run_party(ctx):
    import pandas as pd
    from fate.arch.dataframe import PandasReader
    from fate.ml.ensemble.algo.secureboost.hetero.guest import HeteroSecureBoostGuest
    from fate.ml.ensemble.algo.secureboost.hetero.host import HeteroSecureBoostHost

    role = "guest" if ctx.is_on_guest else "host"
    request = json.loads(Path("request.json").read_text(encoding="utf-8"))
    table = pd.read_csv(f"{role}.csv")
    table["match_id"] = table["row_id"]
    reader_args = {"sample_id_name": "row_id", "match_id_name": "match_id", "dtype": "float32",
                   "partition": 1 if os.name == "nt" else 4}
    if ctx.is_on_guest and request["operation"] == "fit":
        reader_args["label_name"] = "target"
    data = PandasReader(**reader_args).to_frame(ctx, table)
    model_path = Path(f"{role}-model.json")
    model_type = HeteroSecureBoostGuest if ctx.is_on_guest else HeteroSecureBoostHost
    if request["operation"] == "fit":
        parameters = request["parameters"]
        options = {"num_trees": parameters["n_estimators"], "max_depth": parameters["max_depth"]}
        if ctx.is_on_guest:
            options.update(objective="binary:bce", learning_rate=parameters["learning_rate"])
        model = model_type(**options)
        model.fit(ctx, data)
        model_path.write_text(json.dumps(model.get_model(), allow_nan=False), encoding="utf-8")
    else:
        model = model_type()
        model.from_model(json.loads(model_path.read_text(encoding="utf-8")))
        prediction = model.predict(ctx, data)
        if ctx.is_on_guest:
            prediction.as_pd_df().loc[:, ["row_id", "predict_score"]].to_csv("scores.csv", index=False)


def main():
    from fate.arch.launchers.multiprocess_launcher import launch

    if sys.argv[1:] == ["--project-v-probe"]:
        from fate.arch.dataframe import PandasReader
        from fate.ml.ensemble.algo.secureboost.hetero.guest import HeteroSecureBoostGuest
        from fate.ml.ensemble.algo.secureboost.hetero.host import HeteroSecureBoostHost

        if all(callable(item) for item in (PandasReader, HeteroSecureBoostGuest, HeteroSecureBoostHost)):
            storage = probe_windows_storage() if os.name == "nt" else ""
            print(f"pyfate/{version('pyfate')} Python/{platform.python_version()} "
                  f"pandas/{version('pandas')} numpy/{version('numpy')}{storage}")
        return
    launch(run_party)


if __name__ == "__main__":
    main()
