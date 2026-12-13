# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp

import mne
import numpy as np
import pandas as pd

from neuralfetch import download
from neuralfetch.bids import BidsEeg
from neuralfetch.utils.montage import set_template_montage
from neuralset.events import study


class Pereira2021Evidence(download.OpenneuroMixin, BidsEeg):
    """Tactile detection EEG study (ds001785): 17 healthy adults report whether they
    felt a near-threshold vibration on the right wrist.

    Experimental Design:
        - EEG recordings (ANT Neuro WaveGuard, 63 scalp electrodes, 1024 Hz,
          reference on AFz)
        - One session of 500 trials per participant, in ten blocks: a fixation
          cross turns green for 2 s, a 100 ms vibration at 230 Hz starts at a
          uniformly random time in this window on 80% of the trials (the others
          are catch trials), and the participant then reports with the left hand
          whether they felt it, and how confident they are
        - The vibration amplitude follows an adaptive staircase around the
          participant's detection threshold, so about half of the stimulated
          trials are detected (hit) and half are not (miss)

    Notes:
        - Only the ``adapt`` task is read: the ``thrup`` and ``thrdown`` threshold
          tasks carry no detection labels. The patient with intractable epilepsy
          (``sub-patient``, ECoG) is left out, and so is sub-19, whose ``.fdt`` file
          holds 1 214 s of the 4 609 s that its ``.set`` header declares, so the
          recording cannot be read.
        - ``events.tsv`` holds onsets in seconds. Each trial has a ``stim-adapt``
          row at the vibration start, followed by its outcome row (``hit``,
          ``miss``, ``cr`` for a correct rejection, ``fa`` for a false alarm) at the
          time of the response; a few trials have no outcome row. ``stimon`` is the latency of the vibration within
          the 2 s window and is not an onset: the vibration signal recorded on the
          ``BIP3`` channel starts 0.059 s after each ``stim-adapt`` row (median of
          398 and 400 stimulated trials in sub-01 and sub-02, standard deviation
          3 ms) whatever ``stimon`` is, and the response comes ``3 - stimon`` s
          plus the response time after the row.
        - Stimulus events are the ``hit`` and ``miss`` trials, placed at the
          vibration start: ``stim-adapt`` onset plus the recorded latency of the
          vibration signal. Catch trials are left out.
        - The recording keeps the 63 scalp electrodes, with MNE's 10-05 template
          positions; the eye and bipolar channels are dropped.
    """

    bibtex: tp.ClassVar[str] = """
    @article{pereira2021evidence,
        author={Pereira, Michael and Megevand, Pierre and Tan, Mi Xue and Chang, Wenwen and Wang, Shuo and Rezai, Ali and Seeck, Margitta and Corniere, Marco and Faivre, Nathan and Blanke, Olaf},
        title={Evidence accumulation relates to perceptual consciousness and monitoring},
        journal={Nature Communications},
        volume={12},
        year={2021},
        doi={10.1038/s41467-021-23540-y}
    }
    """
    url: tp.ClassVar[str] = "https://openneuro.org/datasets/ds001785/versions/1.1.1"
    licence: tp.ClassVar[str] = "CC0-1.0"
    description: tp.ClassVar[str] = (
        "EEG recordings in 17 healthy adults reporting whether they felt a "
        "near-threshold vibration on the right wrist."
    )

    dataset_name: tp.ClassVar[str] = "ds001785"
    dataset_tag: tp.ClassVar[str | None] = "1.1.1"
    download_exclude: tp.ClassVar[tuple[str, ...]] = (
        "derivatives/**",
        "sub-patient/**",
        "**/*task-thrup*",
        "**/*task-thrdown*",
    )
    IGNORE: tp.ClassVar[tuple[str, ...]] = (
        "derivatives",
        "sub-patient",
        "sub-19",
        "task-thrup",
        "task-thrdown",
    )

    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=17,
        num_subjects=17,
        num_events_in_query=399,
        event_types_in_query={"Eeg", "Stimulus"},
        data_shape=(63, 4372080),
        frequency=1024.0,
    )

    _NOT_SCALP: tp.ClassVar[tuple[str, ...]] = ("EOG", "BIP")
    _STIMULUS_ROW: tp.ClassVar[str] = "stim-adapt"
    _OUTCOME_ROWS: tp.ClassVar[tuple[str, ...]] = ("hit", "miss", "cr", "fa")
    _DESCRIPTION: tp.ClassVar[dict[str, str]] = {"hit": "Hit", "miss": "Miss"}
    _CODE: tp.ClassVar[dict[str, int]] = {"Hit": 1, "Miss": 2}
    _VIBRATION_DELAY: tp.ClassVar[float] = 0.059  # seconds, stim-adapt row to vibration
    _DURATION: tp.ClassVar[float] = 0.1

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.BaseRaw:
        raw = mne.io.read_raw_eeglab(self._get_bids_path(timeline).fpath, verbose="ERROR")
        raw.pick([n for n in raw.ch_names if not n.startswith(self._NOT_SCALP)])
        set_template_montage(raw)
        return raw

    def _stimulus_events(self, trials: pd.DataFrame) -> pd.DataFrame:
        """Hit and miss trials of a ``_events.tsv`` table, at the vibration start."""
        start = trials[trials.description == self._STIMULUS_ROW].start.to_numpy()
        outcome = trials[trials.description.isin(self._OUTCOME_ROWS)]
        # a trial can lack its outcome row, so each outcome takes the vibration row
        # that precedes it
        trial = np.searchsorted(start, outcome.start.to_numpy()) - 1
        if (trial < 0).any() or len(set(trial)) != len(trial):
            raise ValueError("Outcome rows do not follow one vibration row each.")
        detected = outcome.description.isin(self._DESCRIPTION).to_numpy()
        outcome, trial = outcome[detected], trial[detected]
        description = outcome.description.map(self._DESCRIPTION)
        return pd.DataFrame(
            dict(
                type="Stimulus",
                start=start[trial] + self._VIBRATION_DELAY,
                duration=self._DURATION,
                description=description.to_numpy(),
                code=description.map(self._CODE).to_numpy(),
            )
        )

    def _load_timeline_events(self, timeline: dict[str, tp.Any]) -> pd.DataFrame:
        fpath = self._get_bids_path(timeline).fpath
        if not fpath.exists():
            raise FileNotFoundError(f"File {fpath} not found.")
        device_row = pd.DataFrame(
            [
                dict(
                    type=self.device,
                    start=0.0,
                    filepath=self._device_filepath(timeline, fpath),
                )
            ]
        )
        trials = self._parse_bids_events(self._find_events_tsv(fpath))
        return pd.concat([device_row, self._stimulus_events(trials)], ignore_index=True)
