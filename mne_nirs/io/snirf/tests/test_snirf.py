# Authors: Robert Luke  <mail@robertluke.net>
#          simplified BSD-3 license

import datetime
import os.path as op

import h5py
import numpy as np
import pandas as pd
import pytest
from mne import create_info
from mne.datasets.testing import data_path, requires_testing_data
from mne.io import RawArray, read_raw_nirx, read_raw_snirf
from mne.preprocessing.nirs import beer_lambert_law, optical_density
from mne.utils import object_diff
from numpy.testing import assert_allclose, assert_array_equal
from snirf import Snirf, validateSnirf

import mne_nirs.datasets.snirf_with_aux as aux
from mne_nirs.io.snirf import SPEC_FORMAT_VERSION, read_snirf_aux_data, write_raw_snirf

fname_nirx_15_0 = op.join(
    data_path(download=False), "NIRx", "nirscout", "nirx_15_0_recording"
)
fname_nirx_15_2 = op.join(
    data_path(download=False), "NIRx", "nirscout", "nirx_15_2_recording"
)
fname_nirx_15_2_short = op.join(
    data_path(download=False), "NIRx", "nirscout", "nirx_15_2_recording_w_short"
)

fname_snirf_aux = aux.data_path(download=False)
fname_snirf_aux_nirsport2 = op.join(
    op.dirname(fname_snirf_aux), "nirsport2_noise_w_aux.snirf"
)

pytest.importorskip("h5py")


@requires_testing_data
@pytest.mark.parametrize(
    "fname", (fname_nirx_15_2_short, fname_nirx_15_2, fname_nirx_15_0)
)
def test_snirf_write_raw(fname, tmpdir):
    """Test reading NIRX files."""
    raw_orig = read_raw_nirx(fname, preload=True)
    subj_info = raw_orig.info["subject_info"]
    his_id = "_".join(  # this is how MNE-Python creates his_id for NIRX files
        subj_info[key]
        for key in ("first_name", "middle_name", "last_name")
        if key in subj_info
    )
    assert raw_orig.info["subject_info"]["his_id"] == his_id
    test_file = tmpdir.join("test_raw.snirf")
    write_raw_snirf(raw_orig, test_file)
    raw = read_raw_snirf(test_file, preload=True)
    # Correct MNE bug with reading
    subj_info = raw.info["subject_info"]
    assert subj_info["his_id"] == his_id

    result = validateSnirf(str(test_file))
    if result.is_valid():
        result.display()
    assert result.is_valid()

    # Check annotations are the same
    assert_allclose(raw.annotations.onset, raw_orig.annotations.onset)
    assert_allclose(
        [float(d) for d in raw.annotations.description],
        [float(d) for d in raw_orig.annotations.description],
    )
    assert_allclose(raw.annotations.duration, raw_orig.annotations.duration)

    # Check data is the same
    assert_allclose(raw.get_data(), raw_orig.get_data())
    assert_array_equal(raw.info.get_channel_types(), raw_orig.info.get_channel_types())

    assert abs(raw_orig.info["meas_date"] - raw.info["meas_date"]) < datetime.timedelta(
        seconds=1
    )

    # Check info object is the same
    obj_diff = object_diff(raw.info, raw_orig.info)
    diffs = ""
    for line in obj_diff.splitlines():
        if (
            ("logno" not in line)
            and ("scanno" not in line)
            and ("his_id" not in line)
            and ("dig" not in line)
            and ("datetime mismatch" not in line)
        ):
            # logno and scanno are not used in processing
            diffs += f"\n{line}"
    assert diffs == ""

    _verify_snirf_required_fields(test_file)
    _verify_snirf_version_str(test_file)

    # make sure one can be written and read with no his_id (e.g., old MNE-Python)
    del raw.info["subject_info"]["his_id"]
    write_raw_snirf(raw, test_file)
    raw = read_raw_snirf(test_file)
    assert raw.info["subject_info"]["his_id"] == his_id


@requires_testing_data
@pytest.mark.parametrize(
    "fname", (fname_nirx_15_2_short, fname_nirx_15_2, fname_nirx_15_0)
)
def test_snirf_write_optical_density(fname, tmpdir):
    """Test writing optical density SNIRF files."""
    raw_nirx = read_raw_nirx(fname, preload=True)
    od_orig = optical_density(raw_nirx)
    test_file = tmpdir.join("test_od.snirf")
    write_raw_snirf(od_orig, test_file)
    od = read_raw_snirf(test_file)
    assert "fnirs_od" in od

    result = validateSnirf(str(test_file))
    if result.is_valid():
        result.display()
    assert result.is_valid()


@requires_testing_data
@pytest.mark.parametrize(
    "fname",
    (
        fname_nirx_15_2,
        fname_nirx_15_2_short,
    ),
)
def test_snirf_write_haemoglobin(fname, tmpdir):
    """Test haemoglobin writing and reading."""
    raw_nirx = read_raw_nirx(fname, preload=True)
    od_orig = optical_density(raw_nirx)
    hb_orig = beer_lambert_law(od_orig)
    assert hb_orig.annotations.duration[0] == 1
    test_file = tmpdir.join("test_raw_hb_no_mod.snirf")
    write_raw_snirf(hb_orig, test_file)

    result = validateSnirf(str(test_file))
    if result.is_valid():
        result.display()
    assert result.is_valid()

    # HBO

    test_file = tmpdir.join("test_raw_hbo_no_mod.snirf")
    write_raw_snirf(hb_orig.copy().pick("hbo"), test_file)

    result = validateSnirf(str(test_file))
    if result.is_valid():
        result.display()
    assert result.is_valid()

    # HBR

    test_file = tmpdir.join("test_raw_hbr_no_mod.snirf")
    write_raw_snirf(hb_orig.copy().pick("hbr"), test_file)

    result = validateSnirf(str(test_file))
    if result.is_valid():
        result.display()
    assert result.is_valid()


@requires_testing_data
@pytest.mark.parametrize("fname", (fname_nirx_15_2,))
def test_snirf_nobday(fname, tmpdir):
    """Ensure writing works when no birthday is present."""
    raw_orig = read_raw_nirx(fname, preload=True)
    raw_orig.info["subject_info"].pop("birthday", None)
    test_file = tmpdir.join("test_raw.snirf")
    write_raw_snirf(raw_orig, test_file)
    raw = read_raw_snirf(test_file)
    assert_allclose(raw.get_data(), raw_orig.get_data())


@requires_testing_data
@pytest.mark.parametrize("fname", (fname_nirx_15_2,))
def test_snirf_extra_atlasviewer(fname, tmpdir):
    """Ensure writing atlasviewer landmarks."""
    raw_orig = read_raw_nirx(fname, preload=True)
    test_file = tmpdir.join("test_raw.snirf")

    write_raw_snirf(raw_orig, test_file, add_montage=False)
    raw = read_raw_snirf(test_file)
    assert len([i["ident"] for i in raw.info["dig"]]) == 35

    write_raw_snirf(raw_orig, test_file, add_montage=True)
    raw = read_raw_snirf(test_file)
    assert len([i["ident"] for i in raw.info["dig"]]) == 129
    snirf = Snirf(str(test_file), "r")
    assert len(snirf.nirs[0].probe.landmarkLabels) == 129
    assert "Fpz" in snirf.nirs[0].probe.landmarkLabels
    assert "P7" in snirf.nirs[0].probe.landmarkLabels
    assert "HP_20" in snirf.nirs[0].probe.landmarkLabels


def _verify_snirf_required_fields(test_file):
    """Test that all required fields are present.

    Uses version 1.1 of the spec:
    https://raw.githubusercontent.com/fNIRS/snirf/v1.1/snirf_specification.md
    """
    required_metadata_fields = [
        "SubjectID",
        "MeasurementDate",
        "MeasurementTime",
        "LengthUnit",
        "TimeUnit",
        "FrequencyUnit",
    ]
    required_measurement_list_fields = [
        "sourceIndex",
        "detectorIndex",
        "wavelengthIndex",
        "dataType",
        "dataTypeIndex",
    ]

    with h5py.File(test_file, "r") as h5:
        # Verify required base fields
        assert "nirs" in h5
        assert "formatVersion" in h5

        # Verify required metadata fields
        assert "metaDataTags" in h5["/nirs"]
        metadata = h5["/nirs/metaDataTags"]
        for field in required_metadata_fields:
            assert field in metadata

        # Verify required data fields
        assert "data1" in h5["/nirs"]
        data1 = h5["/nirs/data1"]
        assert "dataTimeSeries" in data1
        assert "time" in data1

        # Verify required fields for each measurementList
        measurement_lists = [k for k in data1.keys() if k.startswith("measurementList")]
        for ml in measurement_lists:
            for field in required_measurement_list_fields:
                assert field in data1[ml]

        # Verify required fields for each stimulus
        stims = [k for k in h5["/nirs"].keys() if k.startswith("stim")]
        for stim in stims:
            assert "name" in h5["/nirs"][stim]
            assert "data" in h5["/nirs"][stim]

        # Verify probe fields
        assert "probe" in h5["/nirs"]
        probe = h5["/nirs/probe"]
        assert "wavelengths" in probe
        assert "sourcePos3D" in probe or "sourcePos2D" in probe
        assert "detectorPos3D" in probe or "detectorPos2D" in probe


def _verify_snirf_version_str(test_file):
    """Verify that the version string contains the correct spec version."""
    with h5py.File(test_file, "r") as h5:
        version_str = h5["/formatVersion"][()].decode("UTF-8")
        expected_str = SPEC_FORMAT_VERSION
        assert version_str == expected_str


def test_aux_read():
    """Test reading auxiliary data from SNIRF file."""
    raw = read_raw_snirf(fname_snirf_aux)
    a = read_snirf_aux_data(fname_snirf_aux, raw)
    assert type(a) is pd.DataFrame
    assert "accelerometer_2_z" in a
    assert len(a["gyroscope_1_z"]) == len(raw.times)


def test_aux_read_nirsport2():
    """Test aux from non-standard NIRSport2 SNIRF file"""
    raw = read_raw_snirf(fname_snirf_aux_nirsport2)
    a = read_snirf_aux_data(fname_snirf_aux_nirsport2, raw)
    assert "ACCEL_X" in a
    assert "GYRO_X" in a
    assert len(a["ACCEL_X"]) == len(raw.times)


@pytest.mark.parametrize(
    "first, last, collision",
    [
        ("digital", "analog", None),
        ("dark_0", "analog", "dark_0"),
        ("digital", "dark_1", "dark_1"),
        ("digital", "digital", "digital"),
        ("digital", "times", None),
    ],
)
def test_aux_read_multicolumn(tmp_path, first, last, collision):
    """Read mixed auxiliary shapes and reject conflicting column names."""
    raw = RawArray(np.zeros((1, 5)), create_info(["raw"], 2))
    fname = tmp_path / "aux.snirf"
    groups = [
        (first, [0, 2]),
        ("dark", [[10, 20, 30], [18, 16, 32]]),
        (last, [[4], [8]]),
    ]
    with h5py.File(fname, "w") as h5:
        # aux8, aux9, aux10: numeric order differs from lexicographic order
        for idx, (name, data) in enumerate(groups, start=8):
            group = h5.create_group(f"nirs/aux{idx}")
            group["name"] = name
            group["time"] = [0, 2]
            group["dataTimeSeries"] = data

    if collision is not None:
        with pytest.raises(
            ValueError, match=f"Auxiliary column name conflict.*{collision}"
        ):
            read_snirf_aux_data(fname, raw)
        return

    result = read_snirf_aux_data(fname, raw)
    assert list(result.columns) == [first, "dark_0", "dark_1", "dark_2", last]
    assert result.index.name == "times"
    assert_array_equal(result.index, raw.times)
    times = raw.times
    assert_allclose(
        result.to_numpy(),
        np.column_stack(
            [times, 10 + 4 * times, 20 - 2 * times, 30 + times, 4 + 2 * times]
        ),
    )


@requires_testing_data
@pytest.mark.parametrize(
    "fname",
    (
        fname_nirx_15_2,
        fname_nirx_15_2_short,
    ),
)
def test_snirf_stim_roundtrip(fname, tmpdir):
    """Ensure snirf annotations are written."""
    raw_orig = read_raw_nirx(fname, preload=True)
    assert raw_orig.annotations.duration[0] == 1
    raw_mod = raw_orig.copy()
    test_file = tmpdir.join("test_raw_no_mod.snirf")
    write_raw_snirf(raw_mod, test_file)
    raw = read_raw_snirf(test_file)
    assert_array_equal(raw_orig.annotations.onset, raw.annotations.onset)
    assert_array_equal(raw_orig.annotations.duration, raw.annotations.duration)
    assert_array_equal(raw_orig.annotations.description, raw.annotations.description)


@requires_testing_data
@pytest.mark.parametrize(
    "fname",
    (
        fname_nirx_15_2,
        fname_nirx_15_2_short,
    ),
)
@pytest.mark.parametrize("newduration", (1, 2, 3))
def test_snirf_duration(fname, newduration, tmpdir):
    """Ensure snirf annotations are written to file."""
    pytest.importorskip("mne", "1.4")
    raw_orig = read_raw_nirx(fname, preload=True)
    assert raw_orig.annotations.duration[0] == 1
    raw_mod = raw_orig.copy()
    raw_mod.annotations.set_durations(newduration)
    test_file = tmpdir.join("test_raw_duration.snirf")
    write_raw_snirf(raw_mod, test_file)
    raw = read_raw_snirf(test_file)
    assert raw.annotations.duration[0] == newduration
    assert raw.annotations.duration[-1] == newduration


@requires_testing_data
@pytest.mark.parametrize(
    "fname",
    (
        fname_nirx_15_2,
        fname_nirx_15_2_short,
    ),
)
def test_optical_density_roundtrip(fname, tmpdir):
    """Test optical density writing and reading."""
    raw_nirx = read_raw_nirx(fname, preload=True)
    od_orig = optical_density(raw_nirx)
    assert od_orig.annotations.duration[0] == 1
    test_file = tmpdir.join("test_raw_no_mod.snirf")
    write_raw_snirf(od_orig, test_file)
    od = read_raw_snirf(test_file)
    assert "fnirs_od" in od
    assert_array_equal(od_orig.annotations.onset, od.annotations.onset)
    assert_array_equal(od_orig.annotations.duration, od.annotations.duration)
    assert_array_equal(od_orig.annotations.description, od.annotations.description)
    assert_array_equal(od_orig.get_data(), od.get_data())
    assert_array_equal(od_orig.info.get_channel_types(), od.info.get_channel_types())


@requires_testing_data
@pytest.mark.parametrize(
    "fname",
    (
        fname_nirx_15_2,
        fname_nirx_15_2_short,
    ),
)
def test_haemoglobin_roundtrip(fname, tmpdir):
    """Test haemoglobin writing and reading."""
    raw_nirx = read_raw_nirx(fname, preload=True)
    od_orig = optical_density(raw_nirx)
    hb_orig = beer_lambert_law(od_orig)
    assert hb_orig.annotations.duration[0] == 1
    test_file = tmpdir.join("test_raw_hb_no_mod.snirf")
    write_raw_snirf(hb_orig, test_file)
    hb = read_raw_snirf(test_file)
    assert "hbo" in hb
    assert "hbr" in hb
    assert_array_equal(hb_orig.annotations.onset, hb.annotations.onset)
    assert_array_equal(hb_orig.annotations.duration, hb.annotations.duration)
    assert_array_equal(hb_orig.annotations.description, hb.annotations.description)
    assert_array_equal(hb_orig.get_data(), hb.get_data())
    assert_array_equal(hb_orig.info.get_channel_types(), hb.info.get_channel_types())
    #
    # # HBO
    #
    # hbo = hb_orig.copy().pick("hbo")
    # test_file = tmpdir.join('test_raw_hbo_no_mod.snirf')
    # write_raw_snirf(hbo, test_file)
    # hb = read_raw_snirf(test_file)
    # assert 'hbo' in hb
    # assert 'hbr' not in hb
    # assert_array_equal(hbo.get_data(), hb.get_data())
    # assert_array_equal(hbo.info.get_channel_types(),
    #                    hb.info.get_channel_types())
    #
    # # HBR
    #
    # hbr = hb_orig.copy().pick("hbr")
    # test_file = tmpdir.join('test_raw_hbr_no_mod.snirf')
    # write_raw_snirf(hbr, test_file)
    # hb = read_raw_snirf(test_file)
    # assert 'hbr' in hb
    # assert 'hbo' not in hb
    # assert_array_equal(hbr.get_data(), hb.get_data())
    # assert_array_equal(hbr.info.get_channel_types(),
    #                    hb.info.get_channel_types())


def test_snirf_write_without_metadata(tmpdir):
    """Ensure data without measurement date or subject info can be written."""
    import mne
    import numpy as np

    info = mne.create_info(["S1_D1 760", "S1_D1 850"], 10.0, "fnirs_cw_amplitude")
    for ch in info["chs"]:
        ch["loc"][3:6] = (0.0, 0.0, 0.0)  # source
        ch["loc"][6:9] = (0.03, 0.0, 0.0)  # detector
        ch["loc"][:3] = (0.015, 0.0, 0.0)
        ch["loc"][9] = float(ch["ch_name"].split()[1])
    raw = mne.io.RawArray(1 + 0.1 * np.random.default_rng(0).random((2, 300)), info)
    assert raw.info["meas_date"] is None
    assert raw.info["subject_info"] is None

    test_file = tmpdir.join("test_no_metadata.snirf")
    write_raw_snirf(raw, test_file)
    assert validateSnirf(str(test_file)).is_valid()
    # the measurement date is written as "unknown", which MNE warns about
    with pytest.warns(RuntimeWarning, match="measurement date"):
        raw_read = read_raw_snirf(test_file)
    assert_allclose(raw_read.get_data(), raw.get_data())
