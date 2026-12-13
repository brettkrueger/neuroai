# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import pytest

from neuralfetch.studies import pereira2021evidence
from neuralfetch.studies.pereira2021evidence import Pereira2021Evidence


def trials() -> pd.DataFrame:
    """Four trials as parsed from an ``_events.tsv``: a vibration row, then its
    outcome row at the response time, then the confidence rows."""
    rows = [
        (10.0, "stim-adapt"),
        (13.5, "hit"),
        (14.0, "conf"),
        (20.0, "stim-adapt"),
        (23.1, "cr"),
        (24.0, "conf"),
        (30.0, "stim-adapt"),
        (33.4, "miss"),
        (34.0, "conf"),
        (40.0, "stim-adapt"),
        (43.2, "fa"),
        (44.0, "conf"),
    ]
    return pd.DataFrame(rows, columns=["start", "description"])


def test_stimulus_events_keep_detected_and_missed_vibrations(tmp_path: Path) -> None:
    stim = Pereira2021Evidence(path=tmp_path)._stimulus_events(trials())
    np.testing.assert_allclose(stim.start, [10.059, 30.059])
    assert list(stim.description) == ["Hit", "Miss"]
    assert list(stim.code) == [1, 2]
    assert set(stim.duration) == {0.1}
    assert set(stim.type) == {"Stimulus"}


def test_stimulus_events_skip_trials_without_outcome(tmp_path: Path) -> None:
    stim = Pereira2021Evidence(path=tmp_path)._stimulus_events(trials().drop([1, 2]))
    np.testing.assert_allclose(stim.start, [30.059])  # the miss keeps its own row


def test_stimulus_events_reject_outcomes_without_vibration(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="one vibration row each"):
        Pereira2021Evidence(path=tmp_path)._stimulus_events(trials().drop([6]))


def test_load_raw_keeps_scalp_electrodes_with_positions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    names = ["Fz", "Cz", "EOG", "BIP3", "BIP7"]
    info = mne.create_info(names, 8.0, "eeg")
    recording = mne.io.RawArray(np.ones((5, 16)), info, verbose="ERROR")
    monkeypatch.setattr(
        pereira2021evidence.mne.io, "read_raw_eeglab", lambda *args, **kwargs: recording
    )
    study = Pereira2021Evidence(path=tmp_path)
    monkeypatch.setattr(
        type(study),
        "_get_bids_path",
        lambda self, timeline: type("BidsPath", (), {"fpath": tmp_path / "x.set"})(),
    )
    raw = study._load_raw(dict(subject="01"))
    assert raw.ch_names == ["Fz", "Cz"]
    positions = raw.get_montage().get_positions()["ch_pos"]
    assert all(np.linalg.norm(pos) > 0.05 for pos in positions.values())
