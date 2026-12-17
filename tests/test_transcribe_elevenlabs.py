"""Tests for scripts/transcribe_elevenlabs.py, focused on resume/skip behavior."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import json

import pytest

from scripts.transcribe_elevenlabs import (
    batch_transcribe,
    diarization_warnings,
    find_pending_files,
    group_words_by_speaker,
    transcribe_file,
)


def _make_word(text, start, end, speaker_id, word_type="word"):
    return SimpleNamespace(
        text=text, start=start, end=end, speaker_id=speaker_id, type=word_type
    )


def _make_transcription(words):
    return SimpleNamespace(
        words=words,
        transcription_id="tx_123",
        language_code="ell",
        language_probability=0.99,
        audio_duration_secs=12.5,
    )


def test_find_pending_files_skips_existing_transcripts(tmp_path):
    """Episodes with an existing .txt output are not returned as pending."""
    input_dir = tmp_path / "inputs"
    output_dir = tmp_path / "transcripts_elevenlabs"
    input_dir.mkdir()
    output_dir.mkdir()

    # Filenames with spaces, parentheses, and Greek characters must not break discovery
    done_episode = input_dir / "217._Ιστορία (Part 1).mp3"
    pending_episode = input_dir / "218. Νέο επεισόδιο (Guest X).mp3"
    done_episode.write_bytes(b"fake-audio")
    pending_episode.write_bytes(b"fake-audio")

    (output_dir / f"{done_episode.stem}.txt").write_text(
        "already done", encoding="utf-8"
    )

    pending, skipped_count = find_pending_files(input_dir, output_dir)

    assert skipped_count == 1
    assert [p.name for p in pending] == [pending_episode.name]


@patch("scripts.transcribe_elevenlabs.ElevenLabs")
def test_batch_transcribe_does_not_redo_finished_episodes(
    mock_elevenlabs_cls, tmp_path, monkeypatch
):
    """Rerunning batch_transcribe must only call the API for the missing episode."""
    monkeypatch.setenv("ELEVENLABS_API_KEY", "test-key")

    input_dir = tmp_path / "inputs"
    output_dir = tmp_path / "transcripts_elevenlabs"
    input_dir.mkdir()
    output_dir.mkdir()

    finished = input_dir / "Episode (already done).mp3"
    missing = input_dir / "Episode Νέο.mp3"
    finished.write_bytes(b"fake-audio")
    missing.write_bytes(b"fake-audio")

    (output_dir / f"{finished.stem}.txt").write_text(
        "pre-existing transcript", encoding="utf-8"
    )

    mock_client = MagicMock()
    mock_client.speech_to_text.convert.return_value = _make_transcription(
        [
            _make_word("Γεια", 0.0, 0.5, "Pavlides"),
            _make_word("σου", 0.5, 1.0, "Pavlides"),
        ]
    )
    mock_elevenlabs_cls.return_value = mock_client

    batch_transcribe(input_dir=str(input_dir), output_dir=str(output_dir), batch_size=5)

    # Only the missing episode should have triggered a real transcription call
    assert mock_client.speech_to_text.convert.call_count == 1

    # The previously-finished transcript must be untouched
    assert (output_dir / f"{finished.stem}.txt").read_text(encoding="utf-8") == (
        "pre-existing transcript"
    )

    # The missing episode must now have a transcript written
    new_output = output_dir / f"{missing.stem}.txt"
    assert new_output.exists()
    content = new_output.read_text(encoding="utf-8")
    assert "transcription_id: tx_123" in content
    assert "Παύλος Παυλίδης" in content
    assert "Γεια σου" in content


def test_group_words_splits_on_long_pause_and_speaker_change():
    words = [
        _make_word("α", 0.0, 0.5, "Pavlides"),
        _make_word("β", 0.6, 1.0, "Pavlides"),
        _make_word("γ", 10.0, 10.5, "Pavlides"),  # 9s gap -> new block
        _make_word("δ", 10.6, 11.0, "Psillides"),  # speaker change
    ]
    blocks = group_words_by_speaker(words)
    assert [b[3] for b in blocks] == ["α β", "γ", "δ"]


def test_group_words_caps_block_duration():
    words = [_make_word(str(i), i * 1.0, i * 1.0 + 0.9, "Pavlides") for i in range(150)]
    blocks = group_words_by_speaker(words, max_block_secs=60.0)
    assert len(blocks) >= 3
    assert all(end - start <= 61 for start, end, _, _ in blocks)


def test_unknown_speaker_ids_get_readable_fallback():
    blocks = group_words_by_speaker([_make_word("x", 0, 1, "speaker_1")])
    assert blocks[0][2] == "Speaker 1"


def test_diarization_warnings_flags_dominant_speaker():
    blocks = [(0, 1, "A", "word " * 950), (1, 2, "B", "word " * 10)]
    assert diarization_warnings(blocks)
    balanced = [(0, 1, "A", "word " * 500), (1, 2, "B", "word " * 500)]
    assert not diarization_warnings(balanced)


def _run(tmp_path, client, **kwargs):
    audio = tmp_path / "ep.mp3"
    audio.write_bytes(b"x")
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    with patch("scripts.transcribe_elevenlabs.ElevenLabs", return_value=client), patch(
        "scripts.transcribe_elevenlabs.time.sleep"
    ):
        result = transcribe_file("k", audio, out, **kwargs)
    return result, out


def _ok_client():
    client = MagicMock()
    client.speech_to_text.convert.return_value = _make_transcription(
        [_make_word("Γεια", 0.0, 0.5, "Pavlides")]
    )
    return client


def test_num_speakers_not_forced_and_word_timestamps_requested(tmp_path):
    client = _ok_client()
    _run(tmp_path, client)
    kwargs = client.speech_to_text.convert.call_args.kwargs
    assert "num_speakers" not in kwargs
    assert kwargs["timestamps_granularity"] == "word"

    client = _ok_client()
    _run(tmp_path, client, max_speakers=4, force=True)
    assert client.speech_to_text.convert.call_args.kwargs["num_speakers"] == 4


def test_raw_response_saved_as_json(tmp_path):
    transcription = _make_transcription([_make_word("Γεια", 0.0, 0.5, "Pavlides")])
    transcription.model_dump_json = lambda: json.dumps(
        {"transcription_id": "tx_123", "text": "Γεια"}, ensure_ascii=False
    )
    client = MagicMock()
    client.speech_to_text.convert.return_value = transcription
    (status, *_), out = _run(tmp_path, client)
    assert status == "success"
    raw = json.loads((out / "raw" / "ep.json").read_text(encoding="utf-8"))
    assert raw["transcription_id"] == "tx_123"


def test_transient_errors_are_retried(tmp_path):
    client = _ok_client()
    good = client.speech_to_text.convert.return_value
    client.speech_to_text.convert.side_effect = [RuntimeError("422"), good]
    (status, *_), _ = _run(tmp_path, client)
    assert status == "success"
    assert client.speech_to_text.convert.call_count == 2


def test_quota_errors_are_not_retried(tmp_path):
    client = MagicMock()
    client.speech_to_text.convert.side_effect = RuntimeError("quota_exceeded")
    (status, *_), _ = _run(tmp_path, client)
    assert status == "quota_exceeded"
    assert client.speech_to_text.convert.call_count == 1


def test_force_redoes_and_only_filters(tmp_path):
    inp, out = tmp_path / "in", tmp_path / "out"
    inp.mkdir()
    out.mkdir()
    for n in ("a", "b"):
        (inp / f"{n}.mp3").write_bytes(b"x")
        (out / f"{n}.txt").write_text("old", encoding="utf-8")
    pending, _ = find_pending_files(inp, out, force=True, only="b")
    assert [p.stem for p in pending] == ["b"]
    pending, skipped = find_pending_files(inp, out)
    assert pending == [] and skipped == 2
