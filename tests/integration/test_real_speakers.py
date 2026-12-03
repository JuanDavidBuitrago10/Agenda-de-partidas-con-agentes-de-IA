"""Real OCR (RapidOCR) on a synthetic video laid out like a Meet recording.

Two names are drawn where Meet shows the active speaker's label. Runs with:

    uv run pytest -m integration tests/integration/test_real_speakers.py
"""

import shutil
import subprocess
from pathlib import Path

import pytest

from qa_stories.preprocessing.speakers import OcrModel, RapidOcrReader, _fold, detect_speakers

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg no instalado"),
]


def _label(name: str, start: int, end: int) -> str:
    return (
        f"drawtext=text='{name}':x=1450:y=640:fontsize=32:fontcolor=white:"
        f"enable='between(t,{start},{end})'"
    )


def test_reads_who_is_speaking_from_the_panel(tmp_path: Path, ocr_model: OcrModel) -> None:
    video = tmp_path / "meet.mp4"
    labels = ",".join([_label("Laura Gómez", 0, 3.9), _label("Andrés Pérez", 4, 8)])
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "color=c=0x202124:s=1920x1080:r=5:d=8",
            "-vf", labels, "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video),
        ],
        check=True,
    )  # fmt: skip

    spans = detect_speakers(video, RapidOcrReader(ocr_model))

    # OCR may drop accents ("Gomez"), as it did once on the real meeting.
    assert [(_fold(s.name), s.start_s, s.end_s) for s in spans] == [
        ("laura gomez", 0, 4),
        ("andres perez", 4, 8),
    ]
