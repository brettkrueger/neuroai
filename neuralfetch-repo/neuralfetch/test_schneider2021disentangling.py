# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
from pathlib import Path

import mne
import numpy as np
import pytest

from neuralfetch.studies.schneider2021disentangling import (
    Schneider2021Disentangling,
    _read_bdf,
)

LABELS = ["Fz", "Cz", "TRIG3", "STATUS"]
SFREQ = 4  # samples per one-second record


def write_bdf(path: Path, data: np.ndarray, overlap: int = 0) -> None:
    """A BDF file of ``data`` (signals x samples, in digital units) whose header
    declares ``overlap`` bytes fewer than it holds, as in ds003343: the records start
    at the declared size and the end of the header overwrites their first bytes."""
    n_signals, n_samples = data.shape
    n_records = n_samples // SFREQ
    header_size = 256 * (n_signals + 1) - overlap

    def fields(values: list[str], width: int) -> bytes:
        return "".join(v.ljust(width) for v in values).encode()

    header = b"\xffBIOSEMI".ljust(184) + str(header_size).ljust(8).encode()
    header += b" " * 44 + str(n_records).ljust(8).encode() + "1".ljust(8).encode()
    header += str(n_signals).ljust(4).encode()
    header += fields(LABELS, 16) + b" " * 80 * n_signals
    header += fields(["uV", "uV", "Boolean", "Boolean"], 8)
    header += fields(["-1000"] * n_signals, 8) + fields(["1000"] * n_signals, 8)
    header += fields(["-1000"] * n_signals, 8) + fields(["1000"] * n_signals, 8)
    header += b" " * 80 * n_signals + fields([str(SFREQ)] * n_signals, 8)
    header += b" " * 32 * n_signals
    assert len(header) == 256 * (n_signals + 1)
    records = data.reshape(n_signals, n_records, SFREQ).transpose(1, 0, 2)
    samples = records.reshape(-1).astype("<i4")
    body = samples.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    content = bytearray(header_size + len(body))
    content[header_size:] = body
    content[: len(header)] = header
    path.write_bytes(bytes(content))


@pytest.mark.parametrize(
    "overlap, n_overwritten",
    [(0, 0), (6, 2), (4, 2)],  # 4 bytes: records start mid-sample
)
def test_read_bdf_reads_records_from_the_declared_header_size(
    tmp_path: Path, overlap: int, n_overwritten: int
) -> None:
    data = np.arange(4 * 8).reshape(4, 8) - 16
    data[1, 0] = -1  # sign of the 24-bit samples
    fpath = tmp_path / "recording.bdf"
    write_bdf(fpath, data, overlap=overlap)
    labels, samples, sfreq = _read_bdf(fpath)
    assert labels == LABELS
    assert sfreq == SFREQ
    expected = data.astype(float)
    expected[0, :n_overwritten] = data[0, n_overwritten]  # gain 1
    np.testing.assert_array_equal(samples, expected)


def test_read_bdf_rejects_a_header_over_a_whole_first_record(tmp_path: Path) -> None:
    fpath = tmp_path / "recording.bdf"
    write_bdf(fpath, np.zeros((4, 8)), overlap=3 * SFREQ)
    with pytest.raises(ValueError, match="overwrites"):
        _read_bdf(fpath)


def test_stimulus_events_label_vibration_starts(tmp_path: Path) -> None:
    trigger = np.zeros(2000)
    trigger[[100, 600, 1100, 1500, 1700]] = [62, 70, 82, 90, 82]
    stim = Schneider2021Disentangling(path=tmp_path)._stimulus_events(trigger, 500.0)
    assert list(stim.start) == [0.2, 2.2, 3.4]  # seconds; peaks dropped
    assert list(stim.description) == ["Sham", "Illusion", "Illusion"]
    assert list(stim.code) == [2, 1, 1]
    assert set(stim.duration) == {3.0}
    assert set(stim.type) == {"Stimulus"}


def test_load_raw_keeps_eeg_in_volts_with_positions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fpath = tmp_path / "recording.bdf"
    data = np.zeros((4, 8))
    data[:2] = 100  # microvolts
    write_bdf(fpath, data)
    study = Schneider2021Disentangling(path=tmp_path)
    monkeypatch.setattr(
        type(study),
        "_get_bids_path",
        lambda self, timeline: type("BidsPath", (), {"fpath": fpath})(),
    )
    raw = study._load_raw(dict(subject="13"))
    assert raw.ch_names == ["Fz", "Cz"]
    assert set(raw.get_channel_types()) == {"eeg"}
    np.testing.assert_allclose(raw.get_data(), 100e-6)
    positions = raw.get_montage().get_positions()["ch_pos"]
    assert all(np.linalg.norm(pos) > 0.05 for pos in positions.values())
    assert isinstance(raw, mne.io.BaseRaw)
