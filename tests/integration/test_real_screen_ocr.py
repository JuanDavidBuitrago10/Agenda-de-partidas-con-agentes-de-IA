"""Real OCR on a synthetic video with two shared screens (Meet layout, 1920x1080).

uv run pytest -m integration tests/integration/test_real_screen_ocr.py
"""

import shutil
import subprocess
from pathlib import Path

import pytest

from qa_stories.preprocessing.screen_ocr import OcrDescriber, SceneChangeExtractor, screen_events
from qa_stories.preprocessing.speakers import OcrModel

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg no instalado"),
]


def _screen(text: str, start: int, end: int, color: str) -> str:
    return (
        f"drawbox=x=0:y=0:w=1440:h=1080:color={color}:t=fill:enable='between(t,{start},{end})',"
        f"drawtext=text='{text}':x=80:y=120:fontsize=44:fontcolor=black:"
        f"enable='between(t,{start},{end})'"
    )


def test_reads_the_story_shown_on_screen(tmp_path: Path, ocr_model: OcrModel) -> None:
    video = tmp_path / "meet.mp4"
    screens = ",".join(
        [
            _screen("User Story 172301 Ajustes de Securidad", 0, 13.9, "white"),
            _screen("Swagger UI ItineraryDataSync", 14, 30, "0xdddddd"),
        ]
    )
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "color=c=black:s=1920x1080:r=5:d=30",
            "-vf", screens, "-c:v", "libx264", "-pix_fmt", "yuv420p", str(video),
        ],
        check=True,
    )  # fmt: skip

    events = screen_events(video, tmp_path, SceneChangeExtractor(), OcrDescriber(ocr_model))

    assert [e.t for e in events] == ["00:00:00", "00:00:14"]
    assert events[0].visible_ids == ["172301"]
    assert "Swagger" in events[1].description
    assert all((tmp_path / e.frame).is_file() for e in events)
