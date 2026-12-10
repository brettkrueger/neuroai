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

from neuralfetch.studies.couperus2025pursue import Couperus2025PursueP3

CHANNELS = ["FP1", "Fz", "Cz", "Pz", "Oz", "HEOG R", "HEOG L", "VEOG L"]


def test_stimulus_events_label_targets_like_erp_core(tmp_path: Path) -> None:
    events = pd.DataFrame(
        dict(
            start=[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            duration=[np.nan, 0.002, 0.002, 0.002, 0.002, 0.002, 0.002],
            value=["boundary", "11", "12", "201", "55", "53", "202"],
        )
    )
    stim = Couperus2025PursueP3(path=tmp_path)._stimulus_events(events, "1001")
    assert list(stim.start) == [1.0, 2.0, 4.0, 5.0]  # boundary and responses dropped
    assert list(stim.description) == ["Target", "NonTarget", "Target", "NonTarget"]
    assert list(stim.code) == [1, 2, 1, 2]  # Kappenman2021ErpP3's event_id
    assert list(stim.stimulus) == [11, 12, 55, 53]
    assert set(stim.type) == {"Stimulus"}


def test_stimulus_events_reject_an_unknown_code(tmp_path: Path) -> None:
    events = pd.DataFrame(dict(start=[1.0], duration=[0.002], value=["99"]))
    with pytest.raises(ValueError, match="99"):
        Couperus2025PursueP3(path=tmp_path)._stimulus_events(events, "1001")


def test_stimulus_events_drop_a_known_stray_trigger(tmp_path: Path) -> None:
    events = pd.DataFrame(
        dict(start=[1.674, 2.0], duration=[0.002, 0.002], value=["221", "11"])
    )
    study = Couperus2025PursueP3(path=tmp_path)
    assert list(study._stimulus_events(events, "1109").stimulus) == [11]
    with pytest.raises(ValueError, match="221"):  # stray only for sub-1109
        study._stimulus_events(events, "1001")


def test_load_raw_types_eog_and_places_eeg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def read_raw_eeglab(*args: object, **kwargs: object) -> mne.io.RawArray:
        info = mne.create_info(CHANNELS, 500.0, "misc")  # channels.tsv types are n/a
        return mne.io.RawArray(np.zeros((len(CHANNELS), 10)), info, verbose=False)

    monkeypatch.setattr(mne.io, "read_raw_eeglab", read_raw_eeglab)
    raw = Couperus2025PursueP3(path=tmp_path)._load_raw(
        dict(subject="1001", task="VisualOddball")
    )
    types = dict(zip(raw.ch_names, raw.get_channel_types()))
    assert {types[ch] for ch in CHANNELS[:5]} == {"eeg"}
    assert {types[ch] for ch in CHANNELS[5:]} == {"eog"}
    positions = raw.get_montage().get_positions()["ch_pos"]
    assert set(positions) == set(CHANNELS[:5])
    assert all(np.linalg.norm(pos) > 0.05 for pos in positions.values())
