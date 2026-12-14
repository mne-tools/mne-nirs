# Author: Robert Luke <code@robertluke.net>
#
# License: BSD (3-clause)

import logging

import h5py
import numpy as np
from mne.io import Raw
from pandas import DataFrame, Index
from scipy import interpolate


def read_snirf_aux_data(fname: str, raw: Raw):
    """Read auxiliary data from SNIRF file.

    Reads the auxiliary channel data (e.g. heart rate data,
    accelerometer, etc). The auxiliary data will be resampled
    to match the raw data.

    Parameters
    ----------
    fname : str
        Path to the SNIRF data file.
    raw : Raw
        Instance of raw snirf data as created by read_raw_snirf.

    Returns
    -------
    aux : pandas.DataFrame
        Auxiliary signals indexed by ``raw.times``. Single-channel groups retain
        their SNIRF name. Multi-channel groups use column names of the form
        ``<name>_0``, ``<name>_1``, and so on, in the order stored in the group.

    Raises
    ------
    ValueError
        If an output column name is duplicated.
    """
    with h5py.File(fname, "r") as dat:
        if "nirs" in dat:
            basename = "nirs"
        elif "nirs1" in dat:
            basename = "nirs1"
        else:
            raise RuntimeError("Data does not contain nirs field")

        all_keys = list(dat.get(basename).keys())
        # h5py sorts keys lexicographically (aux1, aux10, aux2), so sort by index
        aux_keys = sorted(
            (i for i in all_keys if i.startswith("aux")),
            key=lambda k: (int(k[3:]) if k[3:].isdigit() else 0, k),
        )
        aux_names = [_decode_name(dat.get(f"{basename}/{k}/name")) for k in aux_keys]
        logging.debug(f"Found auxiliary channels {aux_names}")

        times = raw.times
        data = {}
        for aux, name in zip(aux_keys, aux_names):
            aux_data = np.array(dat.get(f"{basename}/{aux}/dataTimeSeries"))
            aux_time = np.array(dat.get(f"{basename}/{aux}/time"))
            aux_data_interp = interpolate.interp1d(
                aux_time, aux_data, axis=0, bounds_error=False, fill_value="extrapolate"
            )
            matched = aux_data_interp(times)
            if matched.ndim == 2 and matched.shape[1] > 1:
                columns = {f"{name}_{idx}": col for idx, col in enumerate(matched.T)}
            else:
                columns = {name: matched.ravel()}
            conflicting = data.keys() & columns.keys()
            if conflicting:
                raise ValueError(
                    f"Auxiliary column name conflict: {sorted(conflicting)}"
                )
            data.update(columns)

    return DataFrame(data, index=Index(times, name="times"))


def _decode_name(key):
    return np.array(key).item().decode()
