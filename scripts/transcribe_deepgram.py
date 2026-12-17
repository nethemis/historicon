import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import httpx
from deepgram import DeepgramClient
from deepgram.core.api_error import ApiError

from agents.config import config

AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".opus", ".webm"}

# WAVs above this size are converted to MP3 before upload.
LARGE_WAV_MB = 200

# The SDK's default is 60s, far too short to upload a few hundred MB and wait
# for a 1-2 hour episode to be transcribed.
REQUEST_TIMEOUT_SECONDS = 1800

# The SDK retries 408/429/5xx with backoff, up to this many times.
MAX_RETRIES = 3


class TranscriptionSetupError(Exception):
    """A problem that would make every file fail the same way."""


def describe_error(exc):
    """Turn an exception into (human-readable message, is_fatal).

    ``is_fatal`` means every other file would fail identically (bad key, no
    credit), so the batch should stop instead of repeating the same error.
    """
    if isinstance(exc, ApiError):
        status = exc.status_code
        body = exc.body if isinstance(exc.body, dict) else {}
        detail = body.get("err_msg") or body.get("message")
        suffix = f": {detail}" if detail else ""
        if status in (401, 403):
            return (
                f"Deepgram rejected the API key (HTTP {status}{suffix}). "
                "Check DEEPGRAM_API_KEY.",
                True,
            )
        if status == 402:
            return f"Deepgram account is out of credit (HTTP 402{suffix})", True
        if status == 413:
            return "file is too large for Deepgram (HTTP 413)", False
        if status == 400:
            return f"Deepgram could not process the request/audio (HTTP 400{suffix})", False
        if status == 429:
            return (
                f"rate limited by Deepgram (HTTP 429) even after {MAX_RETRIES} retries; "
                "lower transcription_workers in config.json",
                False,
            )
        if status is not None and status >= 500:
            return f"Deepgram server error (HTTP {status}) after {MAX_RETRIES} retries", False
        return f"Deepgram API error (HTTP {status}{suffix})", False
    if isinstance(exc, httpx.TimeoutException):
        return f"request timed out after {REQUEST_TIMEOUT_SECONDS}s", False
    if isinstance(exc, httpx.TransportError):
        return f"network error talking to Deepgram: {exc}", False
    return f"{type(exc).__name__}: {exc}", False


def preflight(audio_files):
    """Fail fast, before spending any credits, on problems that would otherwise
    show up as the same error repeated for every file."""
    if not os.environ.get("DEEPGRAM_API_KEY"):
        raise TranscriptionSetupError(
            "DEEPGRAM_API_KEY is not set. Export it in your shell first."
        )

    needs_ffmpeg = any(
        f.suffix.lower() == ".wav" and f.stat().st_size / (1024 * 1024) > LARGE_WAV_MB
        for f in audio_files
    )
    if needs_ffmpeg and not shutil.which("ffmpeg"):
        raise TranscriptionSetupError(
            "ffmpeg is required to convert large WAV files but was not found "
            "on PATH (brew install ffmpeg)."
        )

    # Free request that validates the key without transcribing anything.
    try:
        DeepgramClient(timeout=30).manage.v1.projects.list()
    except ApiError as e:
        # Only 401 is conclusive: a key restricted to the "usage" scope can get
        # 403 here and still be allowed to transcribe.
        if e.status_code == 401:
            message, _ = describe_error(e)
            raise TranscriptionSetupError(message) from e
        print(f"⚠️  Could not verify API key up front (HTTP {e.status_code}); continuing.")
    except httpx.HTTPError as e:
        raise TranscriptionSetupError(
            f"Cannot reach Deepgram: {type(e).__name__}: {e}"
        ) from e


def select_audio_files(input_path):
    """List audio files, keeping one file per episode.

    ``.wav`` and ``.mp3`` copies of the same episode share a stem and therefore
    an output transcript. Transcribing both wastes credits and makes the two
    workers write the same file, so keep only the largest copy (an interrupted
    conversion can leave a truncated MP3 next to the full WAV).
    """
    by_stem = {}
    for f in sorted(input_path.iterdir()):
        if f.is_file() and f.suffix.lower() in AUDIO_EXTENSIONS:
            by_stem.setdefault(f.stem, []).append(f)

    selected = []
    ignored = 0
    for files in by_stem.values():
        selected.append(max(files, key=lambda f: f.stat().st_size))
        ignored += len(files) - 1
    if ignored:
        print(f"ℹ️  Ignoring {ignored} smaller duplicate copies (same episode as a larger file)\n")
    return selected


def format_timestamp(seconds):
    """Convert seconds to HH:MM:SS.mmm format"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"


def convert_to_mp3(input_file, output_file):
    """Convert audio file to MP3 using ffmpeg.

    Args:
        input_file: Path to input audio file
        output_file: Path for output MP3 file

    Returns:
        True if successful, False otherwise
    """
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-i",
                str(input_file),
                "-vn",  # No video
                "-ar",
                "48000",  # 48kHz sample rate
                "-ac",
                "2",  # Stereo
                "-b:a",
                "128k",  # 128kbps bitrate (good quality, small size)
                "-y",  # Overwrite output file
                str(output_file),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        return True
    except FileNotFoundError:
        # Raised when the ffmpeg binary itself is missing; without this it would
        # be misreported as "audio file not found".
        print("   ❌ ffmpeg is not installed or not on PATH (brew install ffmpeg)")
        return False
    except subprocess.CalledProcessError as e:
        print(f"   ❌ ffmpeg conversion failed: {e.stderr[-500:]}")
        return False


def transcribe_audio(audio_file_path, output_dir=None):
    """
    Transcribe Greek audio using Deepgram's Nova-3 model.

    Args:
        audio_file_path: Path to the audio file to transcribe
        output_dir: Directory to save the transcript (default: from config)

    Returns:
        tuple: (status, filename, message, transcript_length) where status is
        "success", "error" (this file failed) or "fatal" (every file will fail
        the same way, e.g. bad API key or no credit; stop the batch).
    """
    if output_dir is None:
        output_dir = config.deepgram_transcripts_dir

    # Store original file path for error reporting
    original_file_path = audio_file_path
    tmp_dir = None  # holds the temporary MP3 for large WAVs
    tmp_output = None  # transcript is written here, then moved into place

    try:
        # Reads DEEPGRAM_API_KEY from the environment
        client = DeepgramClient(timeout=REQUEST_TIMEOUT_SECONDS)

        # Check file size and convert large WAV files to MP3
        file_path = Path(audio_file_path)
        file_size_mb = file_path.stat().st_size / (1024 * 1024)

        # Large WAVs are converted to MP3 first. The MP3 goes in a temp dir, never
        # next to the source: writing <name>.mp3 into inputs/ could overwrite a
        # different copy of the same episode that another worker is uploading.
        if file_path.suffix.lower() == ".wav" and file_size_mb > LARGE_WAV_MB:
            print(
                f"   🔄 {file_path.name}: large WAV ({file_size_mb:.1f}MB), converting to MP3..."
            )
            tmp_dir = tempfile.mkdtemp(prefix="historicon_")
            mp3_path = Path(tmp_dir) / f"{file_path.stem}.mp3"

            if convert_to_mp3(file_path, mp3_path):
                print(
                    f"   ✅ Converted to MP3: {file_path.name} ({mp3_path.stat().st_size / (1024 * 1024):.1f}MB)"
                )
                audio_file_path = mp3_path  # Use MP3 for transcription
            else:
                return (
                    "error",
                    os.path.basename(original_file_path),
                    "Failed to convert large WAV to MP3",
                    0,
                )

        # Read and transcribe the audio file
        with open(audio_file_path, "rb") as audio_file:
            response = client.listen.v1.media.transcribe_file(
                request=audio_file.read(),
                model=config.deepgram_model,
                language=config.deepgram_language,
                smart_format=True,
                punctuate=True,
                paragraphs=True,
                utterances=True,
                diarize=True,  # Speaker diarization
                request_options={"max_retries": MAX_RETRIES},
            )

        # Extract the transcript. An empty/odd response must be an error, not a
        # blank transcript file: existing outputs are skipped on later runs, so
        # a bad file would never be retried.
        channels = getattr(getattr(response, "results", None), "channels", None)
        if not channels or not channels[0].alternatives:
            return (
                "error",
                os.path.basename(original_file_path),
                "Deepgram returned no transcript (silent or unreadable audio?)",
                0,
            )
        transcript = channels[0].alternatives[0].transcript
        if not transcript.strip():
            return (
                "error",
                os.path.basename(original_file_path),
                "Deepgram returned an empty transcript (silent audio or wrong language?)",
                0,
            )

        # Get output filename (use original filename, not converted MP3 name)
        base_name = os.path.splitext(os.path.basename(original_file_path))[0]
        output_file = os.path.join(output_dir, f"{base_name}.txt")

        # Write to a temp file in the same dir and move it into place at the end,
        # so a crash mid-write can't leave a truncated transcript that later runs
        # would skip as "already done".
        fd, tmp_output = tempfile.mkstemp(dir=output_dir, suffix=".part")

        # Save the transcript with timestamps and speaker separation
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            # Write plain transcript at the top
            f.write("=" * 80 + "\n")
            f.write("FULL TRANSCRIPT\n")
            f.write("=" * 80 + "\n")
            f.write(transcript + "\n\n")

            # Write timestamped utterances with speaker labels
            f.write("=" * 80 + "\n")
            f.write("TIMESTAMPED TRANSCRIPT WITH SPEAKERS\n")
            f.write("=" * 80 + "\n\n")

            # Check if utterances are available
            if hasattr(response.results, "utterances") and response.results.utterances:
                for utterance in response.results.utterances:
                    # Format timestamp
                    start_time = format_timestamp(utterance.start)
                    end_time = format_timestamp(utterance.end)
                    # speaker is Optional[int]: the attribute always exists, it can be None
                    speaker = (
                        f"Speaker {utterance.speaker}"
                        if getattr(utterance, "speaker", None) is not None
                        else "Unknown"
                    )

                    f.write(f"[{start_time} - {end_time}] {speaker}:\n")
                    f.write(f"{utterance.transcript}\n\n")
            else:
                # Fallback to words if utterances not available
                words = response.results.channels[0].alternatives[0].words
                if words:
                    current_speaker = None
                    current_text = []
                    current_start = None

                    for word in words:
                        speaker = (
                            f"Speaker {word.speaker}"
                            if getattr(word, "speaker", None) is not None
                            else "Unknown"
                        )

                        if speaker != current_speaker:
                            # Write previous speaker's segment
                            if current_text:
                                start_time = format_timestamp(current_start)
                                end_time = format_timestamp(
                                    words[words.index(word) - 1].end
                                )
                                f.write(
                                    f"[{start_time} - {end_time}] {current_speaker}:\n"
                                )
                                f.write(f"{' '.join(current_text)}\n\n")

                            # Start new speaker segment
                            current_speaker = speaker
                            current_text = [word.word]
                            current_start = word.start
                        else:
                            current_text.append(word.word)

                    # Write last segment
                    if current_text:
                        start_time = format_timestamp(current_start)
                        end_time = format_timestamp(words[-1].end)
                        f.write(f"[{start_time} - {end_time}] {current_speaker}:\n")
                        f.write(f"{' '.join(current_text)}\n\n")

        os.replace(tmp_output, output_file)
        tmp_output = None  # moved into place; nothing to clean up
        return ("success", base_name, None, len(transcript))

    except FileNotFoundError as e:
        return (
            "error",
            os.path.basename(original_file_path),
            f"File not found: {e.filename or original_file_path}",
            0,
        )
    except Exception as e:
        message, fatal = describe_error(e)
        return (
            "fatal" if fatal else "error",
            os.path.basename(original_file_path),
            message,
            0,
        )
    finally:
        if tmp_output and os.path.exists(tmp_output):
            os.remove(tmp_output)
        if tmp_dir:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def batch_transcribe(input_dir=None, output_dir=None, max_workers=None):
    """
    Transcribe all audio files in input directory using parallel processing.

    Args:
        input_dir: Directory containing audio files (default: from config)
        output_dir: Directory to save transcripts (default: from config)
        max_workers: Number of concurrent transcriptions (default: from config)
    """
    if input_dir is None:
        input_dir = config.audio_input_dir
    if output_dir is None:
        output_dir = config.deepgram_transcripts_dir
    if max_workers is None:
        max_workers = config.transcription_workers

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Find all audio files (one per episode)
    input_path = Path(input_dir)
    if not input_path.is_dir():
        raise TranscriptionSetupError(f"Audio input directory not found: {input_dir}/")
    audio_files = select_audio_files(input_path)

    if not audio_files:
        print(f"No audio files found in {input_dir}/")
        return 0

    print(f"Found {len(audio_files)} audio files in {input_dir}/\n")

    # Filter out already transcribed files
    transcribe_tasks = []
    skipped = 0

    for audio_file in audio_files:
        base_name = audio_file.stem
        output_file = Path(output_dir) / f"{base_name}.txt"

        if output_file.exists():
            print(f"⏭️  Skipping: {audio_file.name} (transcript exists)")
            skipped += 1
        else:
            transcribe_tasks.append(audio_file)

    if not transcribe_tasks:
        print(f"\n✓ All files already transcribed!")
        return 0

    preflight(transcribe_tasks)

    print(
        f"\nStarting transcription of {len(transcribe_tasks)} files ({max_workers} concurrent)...\n"
    )

    # Transcribe files in parallel
    completed = 0
    failed = []  # (filename, message)
    not_attempted = 0
    aborted = False
    total_chars = 0

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all transcription tasks
        future_to_file = {
            executor.submit(transcribe_audio, str(file_path), output_dir): file_path
            for file_path in transcribe_tasks
        }

        # Process completed transcriptions as they finish. This uses wait() rather
        # than as_completed() because cancelling queued futures (below) never
        # notifies as_completed, which would then wait on them forever.
        pending = set(future_to_file)
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                status, filename, message, char_count = future.result()

                if status == "success":
                    print(f"✅ Transcribed: {filename} ({char_count:,} characters)")
                    completed += 1
                    total_chars += char_count
                else:
                    print(f"❌ Error transcribing {filename}: {message}")
                    failed.append((filename, message))
                    if status == "fatal" and not aborted:
                        # Every remaining file would fail the same way, so don't
                        # start them. Files already in flight are left to finish.
                        aborted = True
                        print("\n🛑 Fatal error, not starting any more files.\n")
                        for queued in list(pending):
                            if queued.cancel():  # False if a worker already started it
                                pending.discard(queued)
                                not_attempted += 1

    print("\n" + "=" * 70)
    print("Transcription complete!" if not aborted else "Transcription ABORTED")
    print(f"Completed: {completed} files")
    print(f"Skipped: {skipped} files (already transcribed)")
    if failed:
        print(f"Errors: {len(failed)} files")
    if not_attempted:
        print(f"Not attempted: {not_attempted} files")
    print(f"Total characters transcribed: {total_chars:,}")
    print(f"All transcripts saved in: {output_dir}/")
    if failed:
        print("\nFailed files (re-run the script to retry them):")
        for filename, message in failed:
            print(f"  - {filename}: {message}")
    print("=" * 70)

    return len(failed) + not_attempted


if __name__ == "__main__":
    try:
        failures = batch_transcribe()
    except TranscriptionSetupError as e:
        print(f"❌ {e}", file=sys.stderr)
        sys.exit(1)
    # Non-zero exit so run_pipeline.py doesn't carry on to preprocessing
    sys.exit(1 if failures else 0)
