# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp

import mne
import pandas as pd

from neuralfetch import download
from neuralfetch.bids import BidsEeg
from neuralfetch.utils.montage import set_template_montage
from neuralset.events import study


class Couperus2025PursueP3(download.OpenneuroMixin, BidsEeg):
    """PURSUE P300 visual oddball EEG study (ds007056): the ERP CORE P3 paradigm
    recorded in about 280 undergraduates at three institutions.

    PURSUE recorded the ERP CORE paradigms (Kappenman et al. 2021) at Mount
    Holyoke College, the University of Richmond and Claremont McKenna College in
    2017-18. In the P3 task, one of the letters A-E is the target of a block and
    the other four are non-targets; participants press one button for the target
    and another for non-targets.

    Experimental Design:
        - EEG recordings (BrainVision actiCHamp, 29 EEG + 3 EOG channels, 500 Hz,
          Easy Cap Classic, ground AFz)
        - One recording of about 6.5 minutes per participant
        - Stimulus codes are ERP CORE's: two digits, block target then presented
          letter (1-5 for A-E), so 11/22/33/44/55 are targets and the other 20
          codes non-targets; 201/202 are responses

    Notes:
        - ``channels.tsv`` gives every channel type as ``n/a``: the three
          ``HEOG``/``VEOG`` channels are typed EOG here and the others EEG.
        - The recording ships no positions: EEG channels take MNE's 10-05
          template positions.
        - Stimulus events carry ``code`` 1 (target) or 2 (non-target), the
          ``event_id`` of :class:`Kappenman2021ErpP3`, so the ``p3`` task config
          applies unchanged; the presented code is kept as ``stimulus``.
        - Responses (201/202) and EEGLAB ``boundary`` markers are dropped.
        - sub-1086 and sub-1109 each have one stray trigger (``1`` and ``221``)
          seconds before their first letter; both are dropped via ``_STRAY``.
    """

    bibtex: tp.ClassVar[str] = """
    @misc{couperus2025pursuep3,
        author={Couperus, J. W. and Bukach, C. M. and Reed, C. L.},
        title={PURSUE P300 Visual Oddball},
        year={2025},
        publisher={OpenNeuro},
        doi={10.18112/openneuro.ds007056.v1.1.1},
        url={https://openneuro.org/datasets/ds007056/versions/1.1.1}
    }
    @article{kappenman2021erp,
        title={ERP CORE: An open resource for human event-related potential research},
        author={Kappenman, Emily S. and Farrens, Jaclyn L. and Zhang, Wendy and Stewart, Andrew X. and Luck, Steven J.},
        journal={NeuroImage},
        volume={225},
        pages={117465},
        year={2021},
        doi={10.1016/j.neuroimage.2020.117465}
    }
    """
    url: tp.ClassVar[str] = "https://openneuro.org/datasets/ds007056/versions/1.1.1"
    licence: tp.ClassVar[str] = "CC0-1.0"
    description: tp.ClassVar[str] = (
        "EEG recordings in about 280 undergraduates at three institutions performing "
        "the ERP CORE visual oddball task eliciting P300 potentials."
    )

    dataset_name: tp.ClassVar[str] = "ds007056"
    dataset_tag: tp.ClassVar[str | None] = "1.1.1"

    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=286,
        num_subjects=286,
        num_events_in_query=211,
        event_types_in_query={"Eeg", "Stimulus"},
        data_shape=(29, 200200),
        frequency=500.0,
    )

    _EOG: tp.ClassVar[tuple[str, ...]] = ("HEOG R", "HEOG L", "VEOG L")
    _CODE: tp.ClassVar[dict[str, int]] = {"Target": 1, "NonTarget": 2}
    # (subject, code) of single stray triggers before the task; see Notes
    _STRAY: tp.ClassVar[frozenset[tuple[str, str]]] = frozenset(
        {("1086", "1"), ("1109", "221")}
    )

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.BaseRaw:
        fpath = self._get_bids_path(timeline).fpath
        raw = mne.io.read_raw_eeglab(fpath, verbose="ERROR")
        raw.set_channel_types(
            {ch: "eog" if ch in self._EOG else "eeg" for ch in raw.ch_names},
            verbose="ERROR",
        )
        set_template_montage(raw)
        return raw

    def _stimulus_events(self, events: pd.DataFrame, subject: str) -> pd.DataFrame:
        """Letter presentations of a BIDS ``events.tsv``, labelled target or not."""
        value = events["value"].astype(str)
        stim = events[value.str.fullmatch(r"[1-5][1-5]")].copy()
        known = value.str.fullmatch(r"[1-5][1-5]|20[12]|boundary")
        stray = value.map(lambda code: (subject, code) in self._STRAY)
        unknown = value[~(known | stray)]
        if not unknown.empty:
            raise ValueError(f"Unknown event codes: {sorted(set(unknown))}")
        stimulus = stim["value"].astype(int)
        target = stimulus // 10 == stimulus % 10
        stim["description"] = target.map({True: "Target", False: "NonTarget"})
        stim["code"] = stim["description"].map(self._CODE)
        stim["stimulus"] = stimulus
        stim["type"] = "Stimulus"
        return stim[["type", "start", "duration", "description", "code", "stimulus"]]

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
        events_tsv = self._find_events_tsv(fpath)
        if events_tsv is None:
            raise FileNotFoundError(f"No events.tsv for {fpath}.")
        events = self._parse_bids_events(events_tsv)
        stim = self._stimulus_events(events, timeline["subject"])
        return pd.concat([device_row, stim], ignore_index=True)
