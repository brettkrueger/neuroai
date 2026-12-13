# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import typing as tp
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from neuralfetch import download
from neuralfetch.bids import BidsEeg
from neuralfetch.utils.montage import set_template_montage
from neuralset.events import study


def _read_bdf(fpath: Path) -> tuple[list[str], np.ndarray, float]:
    """Channel labels, samples in the header's physical units and sampling frequency of
    a BDF file whose header may overlap its first data record.

    The records start at the header size the file declares. When that is smaller than
    the header, whose size the number of signals fixes, the end of the header has
    overwritten the first samples of the first signal; they take the value of its first
    intact sample.
    """
    raw = fpath.read_bytes()
    n_signals = int(raw[252:256])
    data_start = int(raw[184:192])
    overlap = 256 * (n_signals + 1) - data_start

    def field(offset: int, width: int) -> list[str]:
        return [
            raw[offset + width * i : offset + width * (i + 1)].decode().strip()
            for i in range(n_signals)
        ]

    # per-signal header fields in file order: label, transducer, unit, physical
    # min/max, digital min/max, prefilter, samples per record, reserved
    labels = field(256, 16)
    offset = 256 + (16 + 80 + 8) * n_signals
    p_min, p_max, d_min, d_max = (
        np.array(field(offset + 8 * n_signals * i, 8), dtype=float) for i in range(4)
    )
    offset += 8 * 4 * n_signals + 80 * n_signals
    n_samples = {int(n) for n in field(offset, 8)}
    if len(n_samples) != 1:
        raise ValueError(f"{fpath} has signals with different sampling rates.")
    (per_record,) = n_samples
    record_size = 3 * per_record * n_signals
    n_records = (len(raw) - data_start) // record_size
    bytes24 = np.frombuffer(
        raw, dtype=np.uint8, count=n_records * record_size, offset=data_start
    ).reshape(-1, 3)
    digital = bytes24[:, 0] | (bytes24[:, 1].astype(np.int32) << 8)
    digital |= bytes24[:, 2].astype(np.int32) << 16
    digital = np.where(digital >= 1 << 23, digital - (1 << 24), digital)
    digital = digital.reshape(n_records, n_signals, per_record)
    if overlap > 0:
        n_overwritten = -(-overlap // 3)
        if n_overwritten >= per_record:
            raise ValueError(
                f"{fpath} has a header that overwrites a whole record of {labels[0]}."
            )
        digital[0, 0, :n_overwritten] = digital[0, 0, n_overwritten]
    digital = digital.transpose(1, 0, 2).reshape(n_signals, -1).astype(float)
    gain = (p_max - p_min) / (d_max - d_min)
    data = (digital - d_min[:, None]) * gain[:, None] + p_min[:, None]
    sfreq = per_record / float(raw[244:252].decode())
    return labels, data, sfreq


class Schneider2021Disentangling(download.OpenneuroMixin, BidsEeg):
    """Tendon-vibration movement illusion EEG study (ds003343): 20 healthy adults
    receive vibration on the left elbow that either evokes the illusion of an
    elbow extension or only a vibration sensation.

    Experimental Design:
        - EEG recordings (g.tec Nautilus, 16 sensorimotor electrodes, 500 Hz,
          right earlobe reference, ground FPz)
        - Three runs per participant (two for sub-25) of 72 three-second
          vibrations each (36 illusion, 36 sham), in randomised order, 1-3 s apart
        - Illusion: biceps tendon at 90 Hz and triceps tendon at 50 Hz; sham:
          both tendons at 70 Hz, with the same mean frequency
        - Each vibration ramps up for 1 s, holds for 1 s and ramps down for 1 s

    Notes:
        - The ``.bdf`` headers declare 4608 (sub-13 to sub-25) or 4352 (sub-27 to
          sub-34) bytes, while the 20 signals they list need 5376. The data records
          start at the declared size, and the file size matches the declared size
          plus the declared record count, so the end of the header overwrites the
          first 256 or 342 samples of ``Fz`` in the first second. MNE cannot read
          the files; ``_read_bdf`` reads them itself and fills those samples.
        - Stimulus events are read from the trigger channel ``TRIG3``, where each
          vibration start is a single-sample pulse of 62 (sham) or 82 (illusion);
          the peak pulses (70, 90) are dropped. These pulses match the
          ``events.tsv`` onsets, which are 1-based sample indices. Stimulus events
          carry ``code`` 1 (illusion) or 2 (sham) and last 3 s.
        - The recording keeps only the 16 EEG channels, with MNE's 10-05 template
          positions.
    """

    bibtex: tp.ClassVar[str] = """
    @misc{schneider2021disentangling,
        author={Schneider, Christoph and Marquis, Renaud and J{\\"o}hr, Jane and Da Silva Lopes, Marina and Ryvlin, Philippe and Serino, Andrea and De Lucia, Marzia and Diserens, Karin},
        title={Disentangling the percepts of illusory movement and sensory stimulation during tendon vibration in the EEG},
        year={2021},
        publisher={OpenNeuro},
        doi={10.18112/openneuro.ds003343.v2.0.1},
        url={https://openneuro.org/datasets/ds003343/versions/2.0.1}
    }
    """
    url: tp.ClassVar[str] = "https://openneuro.org/datasets/ds003343/versions/2.0.1"
    licence: tp.ClassVar[str] = "CC0-1.0"
    description: tp.ClassVar[str] = (
        "EEG recordings in 20 healthy adults receiving tendon vibration on the left "
        "elbow that evokes the illusion of an elbow extension or only a vibration "
        "sensation."
    )

    dataset_name: tp.ClassVar[str] = "ds003343"
    dataset_tag: tp.ClassVar[str | None] = "2.0.1"
    download_exclude: tp.ClassVar[tuple[str, ...]] = ("stimulation_sequences/**",)

    _info: tp.ClassVar[study.StudyInfo] = study.StudyInfo(
        num_timelines=59,
        num_subjects=20,
        num_events_in_query=73,
        event_types_in_query={"Eeg", "Stimulus"},
        data_shape=(16, 198500),
        frequency=500.0,
    )

    _TRIGGER: tp.ClassVar[str] = "TRIG3"
    _NOT_EEG: tp.ClassVar[frozenset[str]] = frozenset(
        {"TRIG1", "TRIG2", "TRIG3", "STATUS"}
    )
    _DESCRIPTION: tp.ClassVar[dict[int, str]] = {82: "Illusion", 62: "Sham"}
    _CODE: tp.ClassVar[dict[str, int]] = {"Illusion": 1, "Sham": 2}
    _DURATION: tp.ClassVar[float] = 3.0

    def _load_raw(self, timeline: dict[str, tp.Any]) -> mne.io.BaseRaw:
        labels, data, sfreq = _read_bdf(self._get_bids_path(timeline).fpath)
        eeg = [i for i, label in enumerate(labels) if label not in self._NOT_EEG]
        info = mne.create_info([labels[i] for i in eeg], sfreq, "eeg")
        raw = mne.io.RawArray(data[eeg] * 1e-6, info, verbose="ERROR")  # µV to V
        set_template_montage(raw)
        return raw

    def _stimulus_events(self, trigger: np.ndarray, sfreq: float) -> pd.DataFrame:
        """Vibration starts of a trigger channel, labelled illusion or sham."""
        start =np.flatnonzero(np.diff(trigger, prepend=0) != 0)
        start = start[np.isin(trigger[start], list(self._DESCRIPTION))]
        description = [self._DESCRIPTION[int(code)] for code in trigger[start]]
        return pd.DataFrame(
            dict(
                type="Stimulus",
                start=start / sfreq,
                duration=self._DURATION,
                description=description,
                code=[self._CODE[d] for d in description],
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
        labels, data, sfreq = _read_bdf(fpath)
        stim = self._stimulus_events(data[labels.index(self._TRIGGER)], sfreq)
        return pd.concat([device_row, stim], ignore_index=True)
