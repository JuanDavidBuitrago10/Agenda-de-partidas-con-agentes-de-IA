"""Speaker names read from the Meet panel (preprocessing/speakers.py), without real OCR."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from qa_stories.domain.models import VoiceEvent
from qa_stories.preprocessing.speakers import (
    Gray,
    NameReader,
    SpeakerSpan,
    assign_speakers,
    clean_name,
    label_frames,
    read_samples,
    to_spans,
)
from qa_stories.preprocessing.timeline import UNKNOWN_SPEAKER


def voice(t: str, speaker: str = UNKNOWN_SPEAKER) -> VoiceEvent:
    return VoiceEvent(t=t, speaker=speaker, text="algo")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Giovani Zago", "Giovani Zago"),
        ("  Valentina   Garzón ", "Valentina Garzón"),
        ("O'Neil", "O'Neil"),
        ("13:06", None),
        ("", None),
        (None, None),
        ("@@@", None),
    ],
)
def test_clean_name(text: str | None, expected: str | None) -> None:
    assert clean_name(text) == expected


def test_to_spans_joins_consecutive_seconds_and_merges_spellings() -> None:
    samples: list[tuple[float, str | None]] = [
        (0, "Valentina Garzón"),
        (1, "Valentina Garzón"),
        (2, "Valentina Garzon"),  # OCR dropped the accent once
        (3, None),
        (4, "Giovani Zago"),
        (5, "Giovani Zago"),
    ]

    spans = to_spans(samples)

    assert spans == [
        SpeakerSpan(start_s=0, end_s=3, name="Valentina Garzón"),
        SpeakerSpan(start_s=4, end_s=6, name="Giovani Zago"),
    ]


def test_assign_speakers_uses_the_name_shown_most_of_the_phrase() -> None:
    spans = [
        SpeakerSpan(start_s=0, end_s=11, name="Laura"),
        SpeakerSpan(start_s=11, end_s=40, name="Andrés"),
    ]
    events = [voice("00:00:00"), voice("00:00:09"), voice("00:00:30")]

    named = assign_speakers(events, spans)

    # 00:00:09 lasts until 00:00:30: mostly Andrés, even though it starts on Laura.
    assert [e.speaker for e in named] == ["Laura", "Andrés", "Andrés"]


def test_assign_speakers_keeps_names_that_were_already_known() -> None:
    spans = [SpeakerSpan(start_s=0, end_s=60, name="Laura")]
    named = assign_speakers([voice("00:00:05", "Camila")], spans)
    assert named[0].speaker == "Camila"


def test_assign_speakers_without_panel_leaves_unknown() -> None:
    events = [voice("00:00:05")]
    assert assign_speakers(events, []) == events
    far = [SpeakerSpan(start_s=100, end_s=110, name="Laura")]
    assert assign_speakers(events, far)[0].speaker == UNKNOWN_SPEAKER


class CountingReader(NameReader):
    """Names a crop by its brightness and counts OCR calls."""

    def __init__(self) -> None:
        self.calls = 0

    def read(self, image: Gray) -> str | None:
        self.calls += 1
        return "Laura Gómez" if image.mean() < 128 else "Andrés Pérez"


def test_ocr_runs_only_when_the_label_changes() -> None:
    dark = np.zeros((60, 480), np.uint8)
    light = np.full((60, 480), 255, np.uint8)
    frames = [(float(i), dark if i < 5 else light) for i in range(10)]
    reader = CountingReader()

    samples = read_samples(iter(frames), reader)

    assert reader.calls == 2
    assert [name for _, name in samples] == ["Laura Gómez"] * 5 + ["Andrés Pérez"] * 5


requires_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg no instalado")


@requires_ffmpeg
def test_label_frames_crops_the_panel_once_per_second(tmp_path: Path) -> None:
    video = tmp_path / "meet.mp4"
    # 1920x1080, 6 s; the name-label area turns white at second 3.
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "color=c=black:s=1920x1080:r=5:d=6",
            "-vf", "drawbox=x=1440:y=625:w=480:h=60:color=white:t=fill:enable='gte(t,3)'",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video),
        ],
        check=True,
    )  # fmt: skip

    frames = list(label_frames(video))

    assert len(frames) == 6
    assert frames[0][1].shape == (60, 480)
    assert [round(float(img.mean())) > 128 for _, img in frames] == [False] * 3 + [True] * 3


def test_clean_name_drops_stray_marks_between_words() -> None:
    assert clean_name("Andrés  : Pérez") == "Andrés Pérez"
    assert clean_name("Giovani Zago 13:06") is None


def test_a_label_seen_before_is_not_read_again() -> None:
    dark = np.zeros((60, 480), np.uint8)
    light = np.full((60, 480), 255, np.uint8)
    # Laura, Andrés, Laura, Andrés: four changes but only two different labels.
    frames = [(float(i), dark if (i // 2) % 2 == 0 else light) for i in range(8)]
    reader = CountingReader()

    samples = read_samples(iter(frames), reader)

    assert reader.calls == 2
    assert [name for _, name in samples] == ["Laura Gómez"] * 2 + ["Andrés Pérez"] * 2 + [
        "Laura Gómez"
    ] * 2 + ["Andrés Pérez"] * 2
