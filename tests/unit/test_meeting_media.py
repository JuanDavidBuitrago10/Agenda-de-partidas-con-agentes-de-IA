"""Phase 5: the specialists' read-only access to a meeting's files (pipeline.LocalMeetingMedia)."""

import shutil
import subprocess
from pathlib import Path

import pytest

from qa_stories.agents.specialists import SpecialistError
from qa_stories.pipeline import LocalMeetingMedia, meeting_folder
from qa_stories.preprocessing.api_transcription import ApiTranscriber, TranscriptionError
from qa_stories.preprocessing.audio import AUDIO_DIR, AUDIO_FILE
from qa_stories.preprocessing.transcription import TranscribedSegment


class FakeTranscriber(ApiTranscriber):
    def __init__(self, fail: bool = False) -> None:
        super().__init__(["a/ear"], "es", "https://router.test", lambda: "k")
        self.fail = fail
        self.files: list[Path] = []

    def transcribe(self, audio: Path) -> list[TranscribedSegment]:
        self.files.append(audio)
        assert audio.is_file()
        if self.fail:
            raise TranscriptionError("caído")
        self.costs.append(0.004)
        return [
            TranscribedSegment(start_s=1.5, end_s=3, text="hay que apagar"),
            TranscribedSegment(start_s=12, end_s=14, text="  "),
        ]


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    folder = meeting_folder(tmp_path, "vid-abc")
    (folder / "frames").mkdir(parents=True)
    (folder / "frames" / "003514.png").write_bytes(b"png")
    (tmp_path / "secret.txt").write_text("no")
    return tmp_path


def test_reads_a_frame_of_the_meeting(data_dir: Path) -> None:
    media = LocalMeetingMedia(data_dir, lambda m: FakeTranscriber())
    assert media.frame_bytes("vid-abc", "frames/003514.png") == b"png"


@pytest.mark.parametrize("frame", ["../../secret.txt", "/etc/passwd"])
def test_never_reads_outside_the_meeting(data_dir: Path, frame: str) -> None:
    media = LocalMeetingMedia(data_dir, lambda m: FakeTranscriber())
    with pytest.raises(SpecialistError, match="fuera de la reunión"):
        media.frame_bytes("vid-abc", frame)


def test_bad_ids_and_missing_files_are_clear_errors(data_dir: Path) -> None:
    media = LocalMeetingMedia(data_dir, lambda m: FakeTranscriber())
    with pytest.raises(SpecialistError):
        media.frame_bytes("../vid-abc", "frames/003514.png")
    with pytest.raises(FileNotFoundError, match="captura"):
        media.frame_bytes("vid-abc", "frames/999999.png")
    with pytest.raises(FileNotFoundError, match="audio"):
        media.transcribe_clip("vid-abc", 0, 10, "a/ear")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="sin ffmpeg")
def test_transcribes_a_clip_with_times_of_the_recording(data_dir: Path) -> None:
    audio = meeting_folder(data_dir, "vid-abc") / AUDIO_DIR / AUDIO_FILE
    audio.parent.mkdir()
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=40",
         "-c:a", "libopus", "-b:a", "32k", str(audio)],
        check=True,
    )  # fmt: skip
    transcriber = FakeTranscriber()
    media = LocalMeetingMedia(data_dir, lambda model_id: transcriber)

    clip = media.transcribe_clip("vid-abc", 20, 30, "a/ear")

    assert [(p.t, p.text) for p in clip.phrases] == [("00:00:21", "hay que apagar")]
    assert clip.cost_usd == pytest.approx(0.004)
    assert not transcriber.files[0].exists()  # the temporary clip is deleted


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="sin ffmpeg")
def test_a_failed_transcription_is_a_specialist_error(data_dir: Path) -> None:
    audio = meeting_folder(data_dir, "vid-abc") / AUDIO_DIR / AUDIO_FILE
    audio.parent.mkdir()
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=5",
         "-c:a", "libopus", str(audio)],
        check=True,
    )  # fmt: skip
    media = LocalMeetingMedia(data_dir, lambda model_id: FakeTranscriber(fail=True))
    with pytest.raises(SpecialistError, match="caído"):
        media.transcribe_clip("vid-abc", 0, 5, "a/ear")
