#!/usr/bin/env python3
import sys
import subprocess
import json
from pathlib import Path

inputs_dir = Path(__file__).parent.parent / "inputs"
mp3_files = sorted(inputs_dir.glob("*.mp3"))

if not mp3_files:
    print("No MP3 files found in inputs folder.")
    sys.exit(0)

total_duration_seconds = 0

for mp3_file in mp3_files:
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(mp3_file)],
            capture_output=True,
            text=True,
            timeout=10
        )
        data = json.loads(result.stdout)
        duration_seconds = float(data["format"]["duration"])
        total_duration_seconds += duration_seconds
        print(f"{mp3_file.name}: {duration_seconds / 60:.1f} minutes")
    except Exception as e:
        print(f"Error processing {mp3_file.name}: {e}", file=sys.stderr)

total_duration_minutes = total_duration_seconds / 60
print(f"\nTotal duration: {total_duration_minutes:.0f} minutes ({total_duration_minutes / 60:.1f} hours)")
