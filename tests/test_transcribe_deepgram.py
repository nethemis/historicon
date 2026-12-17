"""Tests for scripts/transcribe_deepgram.py: error handling and batch behavior."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest
from deepgram.core.api_error import ApiError

from scripts import transcribe_deepgram as td


def _api_error(status, body=None):
    return ApiError(status_code=status, body=body, headers={})


def _response(transcript="Γεια σου κόσμε", utterances=None):
    """Minimal stand-in for a Deepgram ListenV1Response."""
    if utterances is None:
        utterances = [
            SimpleNamespace(start=0.0, end=1.5, speaker=0, transcript="Γεια σου"),
            SimpleNamespace(start=1.5, end=3.0, speaker=None, transcript="κόσμε"),
        ]
    alt = SimpleNamespace(transcript=transcript, words=[])
    return SimpleNamespace(
        results=SimpleNamespace(
            channels=[SimpleNamespace(alternatives=[alt])], utterances=utterances
        )
    )


# --- describe_error ---------------------------------------------------------


@pytest.mark.parametrize("status", [401, 403])
def test_auth_errors_are_fatal_and_mention_the_key(status):
    message, fatal = td.describe_error(
        _api_error(status, {"err_code": "INVALID_AUTH", "err_msg": "Invalid credentials."})
    )
    assert fatal
    assert "DEEPGRAM_API_KEY" in message
    assert "Invalid credentials." in message


def test_out_of_credit_is_fatal():
    message, fatal = td.describe_error(_api_error(402))
    assert fatal
    assert "credit" in message


@pytest.mark.parametrize("status", [400, 413, 429, 500, 503])
def test_per_file_api_errors_are_not_fatal(status):
    message, fatal = td.describe_error(_api_error(status))
    assert not fatal
    assert str(status) in message


def test_timeout_and_network_errors_are_readable_and_not_fatal():
    message, fatal = td.describe_error(httpx.ReadTimeout("slow"))
    assert not fatal and "timed out" in message

    message, fatal = td.describe_error(httpx.ConnectError("boom"))
    assert not fatal and "network" in message


# --- select_audio_files -----------------------------------------------------


def test_duplicate_episode_keeps_largest_file(tmp_path):
    """A truncated MP3 next to the full WAV must not win."""
    (tmp_path / "237._Επεισόδιο.mp3").write_bytes(b"x" * 10)  # truncated
    (tmp_path / "237._Επεισόδιο.wav").write_bytes(b"x" * 1000)
    (tmp_path / "238._Άλλο.mp3").write_bytes(b"x" * 10)
    (tmp_path / "notes.txt").write_text("not audio")

    selected = td.select_audio_files(tmp_path)

    assert sorted(f.name for f in selected) == ["237._Επεισόδιο.wav", "238._Άλλο.mp3"]


# --- transcribe_audio -------------------------------------------------------


@pytest.fixture
def audio(tmp_path):
    path = tmp_path / "ep 1._Ιστορία (Part 1).mp3"
    path.write_bytes(b"fake-audio")
    out = tmp_path / "out"
    out.mkdir()
    return path, out


def _client_returning(response=None, error=None):
    client = MagicMock()
    transcribe = client.listen.v1.media.transcribe_file
    if error is not None:
        transcribe.side_effect = error
    else:
        transcribe.return_value = response
    return client


def test_success_writes_greek_transcript_and_leaves_no_temp_files(audio):
    path, out = audio
    with patch.object(td, "DeepgramClient", return_value=_client_returning(_response())):
        status, name, message, length = td.transcribe_audio(str(path), str(out))

    assert (status, message) == ("success", None)
    assert [p.name for p in out.iterdir()] == [f"{path.stem}.txt"]
    text = (out / f"{path.stem}.txt").read_text(encoding="utf-8")
    assert "[00:00:00.000 - 00:00:01.500] Speaker 0:" in text
    # speaker=None must not render as "Speaker None"
    assert "Speaker None" not in text
    assert "[00:00:01.500 - 00:00:03.000] Unknown:" in text
    assert length == len("Γεια σου κόσμε")


def test_empty_transcript_is_an_error_and_writes_nothing(audio):
    path, out = audio
    client = _client_returning(_response(transcript="   "))
    with patch.object(td, "DeepgramClient", return_value=client):
        status, _, message, _ = td.transcribe_audio(str(path), str(out))

    assert status == "error"
    assert "empty" in message
    # Nothing left behind that a later run would treat as "already transcribed"
    assert list(out.iterdir()) == []


def test_no_channels_is_an_error(audio):
    path, out = audio
    response = SimpleNamespace(results=SimpleNamespace(channels=[], utterances=[]))
    with patch.object(td, "DeepgramClient", return_value=_client_returning(response)):
        status, _, message, _ = td.transcribe_audio(str(path), str(out))

    assert status == "error"
    assert "no transcript" in message


def test_auth_failure_is_reported_as_fatal(audio):
    path, out = audio
    client = _client_returning(error=_api_error(401, {"err_msg": "bad key"}))
    with patch.object(td, "DeepgramClient", return_value=client):
        status, _, message, _ = td.transcribe_audio(str(path), str(out))

    assert status == "fatal"
    assert "DEEPGRAM_API_KEY" in message
    assert list(out.iterdir()) == []


def test_crash_while_writing_leaves_no_partial_transcript(audio):
    """A half-written file would be skipped as 'done' on the next run."""
    path, out = audio
    bad = _response(utterances=[SimpleNamespace(start="oops", end=1, speaker=0, transcript="x")])
    with patch.object(td, "DeepgramClient", return_value=_client_returning(bad)):
        status, *_ = td.transcribe_audio(str(path), str(out))

    assert status == "error"
    assert list(out.iterdir()) == []


def test_large_wav_is_converted_in_a_temp_dir_not_inputs(tmp_path):
    wav = tmp_path / "big.wav"
    wav.write_bytes(b"x" * 2048)
    out = tmp_path / "out"
    out.mkdir()
    seen = {}

    def fake_convert(src, dst):
        seen["dst"] = dst
        dst.write_bytes(b"mp3")
        return True

    with (
        patch.object(td, "LARGE_WAV_MB", 0),
        patch.object(td, "convert_to_mp3", side_effect=fake_convert),
        patch.object(td, "DeepgramClient", return_value=_client_returning(_response())),
    ):
        status, *_ = td.transcribe_audio(str(wav), str(out))

    assert status == "success"
    assert seen["dst"].parent != tmp_path  # not written next to the source
    assert not seen["dst"].exists()  # temp dir cleaned up
    assert sorted(p.name for p in tmp_path.iterdir()) == ["big.wav", "out"]
    assert (out / "big.txt").exists()


def test_missing_ffmpeg_is_not_reported_as_missing_audio(tmp_path, capsys):
    with patch.object(td.subprocess, "run", side_effect=FileNotFoundError("ffmpeg")):
        assert td.convert_to_mp3(tmp_path / "a.wav", tmp_path / "a.mp3") is False
    assert "ffmpeg is not installed" in capsys.readouterr().out


# --- preflight --------------------------------------------------------------


def test_preflight_requires_api_key(monkeypatch):
    monkeypatch.delenv("DEEPGRAM_API_KEY", raising=False)
    with pytest.raises(td.TranscriptionSetupError, match="DEEPGRAM_API_KEY"):
        td.preflight([])


def test_preflight_rejects_a_401_key(monkeypatch):
    monkeypatch.setenv("DEEPGRAM_API_KEY", "bad")
    client = MagicMock()
    client.manage.v1.projects.list.side_effect = _api_error(401)
    with patch.object(td, "DeepgramClient", return_value=client):
        with pytest.raises(td.TranscriptionSetupError, match="rejected the API key"):
            td.preflight([])


def test_preflight_tolerates_403_from_a_scoped_key(monkeypatch):
    """A usage-scoped key can't list projects but can still transcribe."""
    monkeypatch.setenv("DEEPGRAM_API_KEY", "scoped")
    client = MagicMock()
    client.manage.v1.projects.list.side_effect = _api_error(403)
    with patch.object(td, "DeepgramClient", return_value=client):
        td.preflight([])  # must not raise


def test_preflight_fails_when_ffmpeg_needed_but_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("DEEPGRAM_API_KEY", "k")
    wav = tmp_path / "big.wav"
    wav.write_bytes(b"x" * 2048)
    with (
        patch.object(td, "LARGE_WAV_MB", 0),
        patch.object(td.shutil, "which", return_value=None),
    ):
        with pytest.raises(td.TranscriptionSetupError, match="ffmpeg"):
            td.preflight([wav])


# --- batch_transcribe -------------------------------------------------------


def _make_inputs(tmp_path, names):
    inp, out = tmp_path / "inputs", tmp_path / "transcripts"
    inp.mkdir()
    for n in names:
        (inp / n).write_bytes(b"x")
    return inp, out


def test_batch_skips_existing_and_runs_no_preflight_when_nothing_to_do(tmp_path):
    inp, out = _make_inputs(tmp_path, ["a.mp3"])
    out.mkdir()
    (out / "a.txt").write_text("done", encoding="utf-8")

    with (
        patch.object(td, "preflight", side_effect=AssertionError("no key needed")),
        patch.object(td, "transcribe_audio") as transcribe,
    ):
        assert td.batch_transcribe(str(inp), str(out), max_workers=2) == 0
    transcribe.assert_not_called()


def test_batch_reports_failures_in_return_value(tmp_path, capsys):
    inp, out = _make_inputs(tmp_path, ["a.mp3", "b.mp3"])

    def fake(path, output_dir):
        name = path.rsplit("/", 1)[-1]
        if name == "a.mp3":
            return ("success", "a", None, 10)
        return ("error", name, "HTTP 400 bad audio", 0)

    with patch.object(td, "preflight"), patch.object(td, "transcribe_audio", side_effect=fake):
        failures = td.batch_transcribe(str(inp), str(out), max_workers=1)

    assert failures == 1
    printed = capsys.readouterr().out
    assert "Failed files" in printed and "b.mp3: HTTP 400 bad audio" in printed


def test_batch_stops_queueing_after_a_fatal_error(tmp_path, capsys):
    names = [f"{i:02d}.mp3" for i in range(8)]
    inp, out = _make_inputs(tmp_path, names)
    calls = []

    def fake(path, output_dir):
        calls.append(path)
        return ("fatal", path.rsplit("/", 1)[-1], "key rejected", 0)

    with patch.object(td, "preflight"), patch.object(td, "transcribe_audio", side_effect=fake):
        failures = td.batch_transcribe(str(inp), str(out), max_workers=1)

    # With one worker, only the first file runs; the other seven are cancelled.
    assert len(calls) == 1
    assert failures == 8  # 1 failed + 7 not attempted => non-zero exit
    printed = capsys.readouterr().out
    assert "ABORTED" in printed
    assert "Not attempted: 7" in printed


def test_missing_input_dir_is_a_setup_error(tmp_path):
    with pytest.raises(td.TranscriptionSetupError, match="not found"):
        td.batch_transcribe(str(tmp_path / "nope"), str(tmp_path / "out"))
