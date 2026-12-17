"""Batch-transcribe all podcast episodes (.mp3 in inputs/) using ElevenLabs Speech-to-Text.

Diarizes against the ElevenLabs workspace speaker library (Pavlides/Psillides) and
writes plain-text timestamped transcripts to transcripts_elevenlabs/. Skips episodes
that already have an output file, so a broken/interrupted run can be safely resumed.
"""

import argparse
import os
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from elevenlabs.client import ElevenLabs

from agents.config import config

DEFAULT_OUTPUT_DIR = config.elevenlabs_transcripts_dir
# Firing too many concurrent large-file multipart STT uploads (e.g. 10) appears to
# exceed an undocumented ElevenLabs gateway concurrency limit: some requests come
# back with a 422 claiming model_id is missing, even though it's always sent.
DEFAULT_BATCH_SIZE = 5
# Blocks are also split on silences and capped in length so timestamps stay useful
# for retrieval even when diarization fails to separate speakers.
MAX_WORD_GAP_SECS = 2.0
MAX_BLOCK_SECS = 60.0
# Warn when one speaker holds more than this share of the words (likely collapsed diarization)
DOMINANT_SPEAKER_SHARE = 0.9
MIN_WORDS_FOR_DIARIZATION_CHECK = 500
MAX_ATTEMPTS = 3
RETRY_BACKOFF_SECS = 5
RAW_SUBDIR = "raw"
# Caps how many pending files a single run transcribes; 0 or -1 means no limit
MAX_INPUTS = 1000

# Registered ElevenLabs workspace speaker library IDs -> full Greek names
SPEAKER_NAME_MAP = {
    "Pavlides": "Παύλος Παυλίδης",
    "Psillides": "Κωνσταντίνος Ψυλλίδης",
}

# Bias transcription towards recurring names/terms specific to this podcast
KEYTERMS = [
    "Κωνσταντίνος Ψυλλίδης",
    "Παύλος Παυλίδης",
    "Historicon",
    "podcast",
    "patreon",
    "patreons",
]


def format_timestamp(seconds):
    """Convert seconds to HH:MM:SS.mmm format"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"


def speaker_label(speaker_id):
    """Map an ElevenLabs speaker id to a readable name (e.g. speaker_1 -> Speaker 1)."""
    if speaker_id in SPEAKER_NAME_MAP:
        return SPEAKER_NAME_MAP[speaker_id]
    if speaker_id and speaker_id.startswith("speaker_"):
        return f"Speaker {speaker_id.removeprefix('speaker_')}"
    return speaker_id


def group_words_by_speaker(
    words, max_gap=MAX_WORD_GAP_SECS, max_block_secs=MAX_BLOCK_SECS
):
    """Group word-level entries into timestamped blocks.

    A new block starts on a speaker change, a silence longer than max_gap, or when
    the block exceeds max_block_secs.
    """
    blocks = []
    current_speaker = None
    current_words = []
    current_start = None
    current_end = None

    for word in words:
        if word.type != "word":
            continue

        speaker = speaker_label(word.speaker_id)

        new_block = (
            speaker != current_speaker
            or word.start - current_end > max_gap
            or word.end - current_start > max_block_secs
        )
        if new_block:
            if current_words:
                blocks.append(
                    (
                        current_start,
                        current_end,
                        current_speaker,
                        " ".join(current_words),
                    )
                )
            current_speaker = speaker
            current_words = [word.text]
            current_start = word.start
        else:
            current_words.append(word.text)

        current_end = word.end

    if current_words:
        blocks.append(
            (current_start, current_end, current_speaker, " ".join(current_words))
        )

    return blocks


def diarization_warnings(blocks):
    """Return warnings when diarization looks collapsed (one speaker dominates)."""
    counts = {}
    for _, _, speaker, text in blocks:
        counts[speaker] = counts.get(speaker, 0) + len(text.split())
    total = sum(counts.values())
    if total < MIN_WORDS_FOR_DIARIZATION_CHECK:
        return []
    speaker, count = max(counts.items(), key=lambda kv: kv[1])
    if count / total > DOMINANT_SPEAKER_SHARE:
        return [
            f"{speaker} has {count / total:.0%} of the words; diarization may have collapsed"
        ]
    return []


def _write_atomic(path, text):
    """Write text via a temp file + rename so a killed run never leaves a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=path.parent, suffix=".tmp", prefix=path.stem)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp_path, path)
    except Exception:
        os.remove(tmp_path)
        raise


def _convert_with_retry(client, audio_path, **kwargs):
    """Call STT, retrying transient failures (the API returns spurious 422s/5xx)."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            with open(audio_path, "rb") as audio_file:
                return client.speech_to_text.convert(file=audio_file, **kwargs)
        except Exception as e:
            if "quota_exceeded" in str(e) or attempt == MAX_ATTEMPTS:
                raise
            time.sleep(RETRY_BACKOFF_SECS * attempt)


def transcribe_file(
    api_key, audio_path, output_dir, max_speakers=None, force=False
):
    """
    Transcribe a single audio file with ElevenLabs and write a timestamped transcript.

    Args:
        api_key: ElevenLabs API key. A fresh client is created per call because the
            SDK's generated client is not safe to share across threads (concurrent
            calls can race on shared request-building state and drop fields).
        audio_path: Path to the audio file to transcribe.
        output_dir: Directory to save the transcript.
        max_speakers: Optional upper bound on speakers; unset lets ElevenLabs detect
            the count (episodes have varying numbers of guests).
        force: Re-transcribe even if an output file exists.

    Returns:
        tuple: (status, filename, message, audio_duration_secs)
        status: "success" | "skipped" | "error"
    """
    audio_path = Path(audio_path)
    output_path = Path(output_dir) / f"{audio_path.stem}.txt"

    # Resume support: never redo an episode that already finished
    if output_path.exists() and not force:
        return ("skipped", audio_path.name, None, 0)

    try:
        # Default SDK timeout (240s) is too short for multi-hour podcast episodes
        client = ElevenLabs(api_key=api_key, timeout=3600.0)
        request = dict(
            model_id="scribe_v2",
            language_code="ell",
            diarize=True,
            use_speaker_library=True,
            timestamps_granularity="word",
            keyterms=KEYTERMS,
        )
        if max_speakers:
            request["num_speakers"] = max_speakers
        transcription = _convert_with_retry(client, audio_path, **request)

        # Keep the full word-level response so re-segmentation or cleanup never
        # requires paying for another transcription.
        if hasattr(transcription, "model_dump_json"):
            _write_atomic(
                Path(output_dir) / RAW_SUBDIR / f"{audio_path.stem}.json",
                transcription.model_dump_json(),
            )

        blocks = group_words_by_speaker(transcription.words)
        warnings = diarization_warnings(blocks)

        lines = [
            f"# episode: {audio_path.stem}",
            f"# transcription_id: {transcription.transcription_id}",
            f"# language_code: {transcription.language_code}",
            f"# language_probability: {transcription.language_probability}",
            f"# audio_duration_secs: {transcription.audio_duration_secs}",
        ]
        lines += [f"# WARNING: {w}" for w in warnings]
        lines.append("")
        for start, end, speaker, text in blocks:
            lines.append(
                f"[{format_timestamp(start)} - {format_timestamp(end)}] {speaker}:"
            )
            lines.append(f"{text}\n")
        _write_atomic(output_path, "\n".join(lines) + "\n")

        return (
            "success",
            audio_path.name,
            "; ".join(warnings) or None,
            transcription.audio_duration_secs or 0,
        )

    except Exception as e:
        error_msg = str(e)
        if "quota_exceeded" in error_msg:
            return ("quota_exceeded", audio_path.name, error_msg, 0)
        return ("error", audio_path.name, error_msg, 0)


def find_pending_files(input_dir, output_dir, force=False, only=None):
    """Return (pending, skipped_count): .mp3 files without an existing transcript.

    force treats existing transcripts as pending; only restricts to one episode stem.
    """
    input_path = Path(input_dir)
    audio_files = sorted(
        f
        for f in input_path.iterdir()
        if f.is_file()
        and f.suffix.lower() == ".mp3"
        and (only is None or f.stem == only)
    )

    pending = []
    skipped = 0
    for audio_file in audio_files:
        output_file = Path(output_dir) / f"{audio_file.stem}.txt"
        if output_file.exists() and not force:
            skipped += 1
        else:
            pending.append(audio_file)

    return pending, skipped


def batch_transcribe(
    input_dir=None,
    output_dir=DEFAULT_OUTPUT_DIR,
    batch_size=DEFAULT_BATCH_SIZE,
    dry_run=False,
    max_speakers=None,
    force=False,
    only=None,
):
    """
    Transcribe all .mp3 files in input_dir with ElevenLabs, in batches.

    Args:
        input_dir: Directory containing audio files (default: from config).
        output_dir: Directory to save transcripts.
        batch_size: Number of episodes submitted concurrently per batch.
        dry_run: If True, only list what would be transcribed; no API calls.
        max_speakers: Optional speaker-count upper bound (default: auto-detect).
        force: Re-transcribe episodes that already have a transcript.
        only: Restrict the run to the episode with this file stem.
    """
    if input_dir is None:
        input_dir = config.audio_input_dir

    os.makedirs(output_dir, exist_ok=True)

    tasks, skipped = find_pending_files(input_dir, output_dir, force, only)

    total_found = len(tasks) + skipped
    if total_found == 0:
        print(f"No .mp3 files found in {input_dir}/")
        return

    print(f"Found {total_found} .mp3 files in {input_dir}/")
    if skipped:
        print(f"⏭️  {skipped} already transcribed, skipping")

    if not tasks:
        print("\n✓ All files already transcribed!")
        return

    if MAX_INPUTS not in (0, -1) and len(tasks) > MAX_INPUTS:
        print(
            f"\nCapping this run to {MAX_INPUTS} of {len(tasks)} pending files (MAX_INPUTS)"
        )
        tasks = tasks[:MAX_INPUTS]

    if dry_run:
        print(f"\n[dry-run] Would transcribe {len(tasks)} files:")
        for task in tasks:
            print(f"  - {task.name}")
        return

    api_key = os.environ.get("ELEVENLABS_API_KEY")
    if not api_key:
        print("❌ ELEVENLABS_API_KEY not set. Run `secrets` first.")
        sys.exit(1)

    print(
        f"\nStarting transcription of {len(tasks)} files "
        f"({batch_size} concurrent)...\n"
    )

    completed = 0
    errors = 0
    total_audio_secs = 0.0
    quota_exceeded = False

    with ThreadPoolExecutor(max_workers=batch_size) as executor:
        future_to_file = {}
        task_queue = list(tasks)

        # Submit initial batch
        for _ in range(min(batch_size, len(task_queue))):
            audio_file = task_queue.pop(0)
            future = executor.submit(
                transcribe_file, api_key, audio_file, output_dir, max_speakers, force
            )
            future_to_file[future] = audio_file

        # Process completions and submit next task from queue
        # Use set() to track all pending futures; as_completed only monitors those
        # passed to it initially, so we need to keep creating a fresh snapshot.
        while future_to_file:
            for future in as_completed(future_to_file):
                status, filename, message, audio_duration_secs = future.result()
                future_to_file.pop(future)

                if status == "success":
                    print(
                        f"✅ Transcribed: {filename} ({audio_duration_secs:.0f}s of audio)"
                    )
                    if message:
                        print(f"⚠️  {filename}: {message}")
                    completed += 1
                    total_audio_secs += audio_duration_secs
                elif status == "quota_exceeded":
                    print(f"⚠️  Quota exceeded: {filename}")
                    print(f"   {message}")
                    quota_exceeded = True
                    errors += 1
                elif status == "error":
                    print(f"❌ Error transcribing {filename}: {message}")
                    errors += 1

                # Submit next task if available (but stop if quota exceeded)
                if task_queue and not quota_exceeded:
                    audio_file = task_queue.pop(0)
                    future = executor.submit(
                        transcribe_file,
                        api_key,
                        audio_file,
                        output_dir,
                        max_speakers,
                        force,
                    )
                    future_to_file[future] = audio_file
                    break  # Re-enter as_completed with the updated dict
                elif quota_exceeded:
                    # Don't submit more, but let in-flight tasks finish
                    break

    print("\n" + "=" * 70)
    if quota_exceeded:
        print("⚠️  Transcription stopped (quota exceeded)")
        pending = len(task_queue)
        print(f"Completed: {completed} files")
        print(f"Pending: {pending} files (not transcribed)")
        print(f"Skipped: {skipped} files (already transcribed)")
    else:
        print("✅ Transcription complete!")
        print(f"Completed: {completed} files")
        print(f"Skipped: {skipped} files (already transcribed)")
    if errors > 0:
        print(f"Errors: {errors} files")
    print(f"Total audio transcribed: {total_audio_secs / 3600:.1f} hours")
    print(f"All transcripts saved in: {output_dir}/")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default=None, help="Directory of .mp3 files")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Concurrent transcriptions per batch (default: 5)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List files that would be transcribed without calling the API",
    )
    parser.add_argument(
        "--max-speakers",
        type=int,
        default=None,
        help="Upper bound on speakers (default: auto-detect)",
    )
    parser.add_argument(
        "--force", action="store_true", help="Re-transcribe existing transcripts"
    )
    parser.add_argument("--only", default=None, help="Only this episode (file stem)")
    args = parser.parse_args()

    batch_transcribe(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        dry_run=args.dry_run,
        max_speakers=args.max_speakers,
        force=args.force,
        only=args.only,
    )


if __name__ == "__main__":
    main()
