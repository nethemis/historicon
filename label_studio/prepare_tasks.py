#!/usr/bin/env python3
"""Prepare Label Studio tasks from a processed transcript + audio file.

Parses a processed transcript file (format: [HH:MM:SS.mmm - HH:MM:SS.mmm] Speaker: text)
into individual segments, trims the source audio into per-segment clips using pydub,
and generates a Label Studio tasks JSON file for import.

Usage:
    uv run python label_studio/prepare_tasks.py [TRANSCRIPT_PATH] [AUDIO_PATH]

Defaults to episode 217 if no arguments are provided.

Outputs:
    label_studio/audio_clips/<episode_slug>/seg_NNN.mp3  — one clip per segment
    label_studio/tasks.json                              — Label Studio tasks JSON
"""

import json
import re
import sys
from pathlib import Path

from pydub import AudioSegment

# ── Defaults ──────────────────────────────────────────────────────────────────
DEFAULT_TRANSCRIPT = Path(
    "transcripts_processed/217._Ιστορία_της_Μαφίας_Lucky_Luciano.txt"
)
DEFAULT_AUDIO = Path("inputs/217._Ιστορία_της_Μαφίας_Lucky_Luciano.mp3")

LABEL_STUDIO_DIR = Path(__file__).resolve().parent
AUDIO_CLIPS_DIR = LABEL_STUDIO_DIR / "audio_clips"
TASKS_JSON = LABEL_STUDIO_DIR / "tasks.json"

# Regex for: [HH:MM:SS.mmm - HH:MM:SS.mmm] Speaker Name: text
SEGMENT_RE = re.compile(
    r"^\[(\d{2}:\d{2}:\d{2}\.\d{3})\s*-\s*(\d{2}:\d{2}:\d{2}\.\d{3})\]\s*(.+?):\s*(.*)$"
)


def timestamp_to_ms(ts: str) -> int:
    """Convert HH:MM:SS.mmm to milliseconds."""
    h, m, s = ts.split(":")
    return int(float(h) * 3_600_000 + float(m) * 60_000 + float(s) * 1000)


def slugify(name: str) -> str:
    """Create a filesystem-friendly slug from an episode name."""
    # Remove extension, replace spaces/special chars with underscores
    stem = Path(name).stem
    return re.sub(r"[^\w\-.]", "_", stem)


def parse_transcript(transcript_path: Path) -> list[dict]:
    """Parse a processed transcript file into a list of segment dicts.

    Each segment dict has: start_time, end_time, speaker, text, segment_index
    """
    segments: list[dict] = []
    text = transcript_path.read_text(encoding="utf-8")

    for idx, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        match = SEGMENT_RE.match(line)
        if not match:
            print(
                f"⚠️  Line {idx} does not match expected format, skipping: {line[:80]}..."
            )
            continue
        start_time, end_time, speaker, seg_text = match.groups()
        segments.append(
            {
                "segment_index": len(segments) + 1,
                "start_time": start_time,
                "end_time": end_time,
                "speaker": speaker.strip(),
                "text": seg_text.strip(),
            }
        )
    return segments


def trim_audio_segments(
    audio_path: Path, segments: list[dict], episode_slug: str
) -> list[dict]:
    """Trim the source audio into per-segment clips.

    Returns the segments with an added 'audio_clip_path' field (relative to label_studio/).
    """
    print(f"🎵 Loading audio: {audio_path.name}")
    audio = AudioSegment.from_file(audio_path)
    total_duration_ms = len(audio)
    print(f"   Total duration: {total_duration_ms / 1000:.1f}s")

    clip_dir = AUDIO_CLIPS_DIR / episode_slug
    clip_dir.mkdir(parents=True, exist_ok=True)

    tasks: list[dict] = []

    for seg in segments:
        start_ms = timestamp_to_ms(seg["start_time"])
        end_ms = timestamp_to_ms(seg["end_time"])

        # Clamp to audio duration
        if start_ms >= total_duration_ms:
            print(
                f"   ⚠️  Segment {seg['segment_index']}: start beyond audio duration, skipping"
            )
            continue
        if end_ms > total_duration_ms:
            print(
                f"   ⚠️  Segment {seg['segment_index']}: end clamped from {seg['end_time']} to audio end"
            )
            end_ms = total_duration_ms

        clip = audio[start_ms:end_ms]
        clip_filename = f"seg_{seg['segment_index']:03d}.mp3"
        clip_path = clip_dir / clip_filename
        clip.export(clip_path, format="mp3")

        # URL for Label Studio local files serving
        # LOCAL_FILES_DOCUMENT_ROOT is set to label_studio/, so the path
        # relative to that root is audio_clips/<slug>/<clip>
        rel_path = f"audio_clips/{episode_slug}/{clip_filename}"
        audio_url = f"/data/local-files/?d={rel_path}"

        task = {
            "audio": audio_url,
            "original": seg["text"],
            "speaker": seg["speaker"],
            "start_time": seg["start_time"],
            "end_time": seg["end_time"],
            "segment_index": str(seg["segment_index"]),
            "episode_name": audio_path.stem,
            "prefilled_transcript": f"{seg['speaker']}: {seg['text']}",
        }
        tasks.append(task)

        duration_s = (end_ms - start_ms) / 1000
        print(
            f"   ✅ Seg {seg['segment_index']:03d}: {seg['start_time']} → {seg['end_time']} "
            f"({duration_s:.1f}s) [{seg['speaker']}]"
        )

    return tasks


def main() -> None:
    transcript_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_TRANSCRIPT
    audio_path = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_AUDIO

    if not transcript_path.exists():
        print(f"❌ Transcript not found: {transcript_path}", file=sys.stderr)
        sys.exit(1)
    if not audio_path.exists():
        print(f"❌ Audio not found: {audio_path}", file=sys.stderr)
        sys.exit(1)

    print(f"📄 Transcript: {transcript_path}")
    print(f"🎵 Audio:      {audio_path}")
    print()

    # 1. Parse transcript into segments
    segments = parse_transcript(transcript_path)
    print(f"📋 Parsed {len(segments)} segments\n")

    if not segments:
        print("❌ No segments found in transcript", file=sys.stderr)
        sys.exit(1)

    # 2. Trim audio into per-segment clips
    episode_slug = slugify(audio_path.name)
    tasks = trim_audio_segments(audio_path, segments, episode_slug)

    # 3. Write tasks JSON
    TASKS_JSON.write_text(
        json.dumps(tasks, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n📦 Wrote {len(tasks)} tasks to {TASKS_JSON}")
    print(f"📁 Audio clips in {AUDIO_CLIPS_DIR / episode_slug}")
    print(f"\n🚀 Ready! Start Label Studio with:")
    print(
        f"   LOCAL_FILES_SERVING_ENABLED=true "
        f"LOCAL_FILES_DOCUMENT_ROOT={LABEL_STUDIO_DIR} "
        f"uv run label-studio start "
        f"--label-config {LABEL_STUDIO_DIR / 'labeling_config.xml'} "
        f"--data-dir {LABEL_STUDIO_DIR} "
        f"--port 8080 -b --enable-legacy-api-token"
    )
    print(f"\n   Then import {TASKS_JSON} via the Label Studio UI (Data Import tab).")


if __name__ == "__main__":
    main()
