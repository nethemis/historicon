"""Trim an audio file to its first N seconds.

Usage:
    uv run python scripts/trim_audio.py INPUT.mp3 OUTPUT.mp3 [SECONDS]

SECONDS defaults to 28.
"""

import sys
from pathlib import Path

from pydub import AudioSegment


def trim(src: Path, dst: Path, seconds: float) -> None:
    audio = AudioSegment.from_file(src)
    audio[: int(seconds * 1000)].export(dst, format=dst.suffix.lstrip(".") or "mp3")
    print(f"✓ Wrote {dst} ({seconds}s from {src.name})")


def main() -> None:
    if len(sys.argv) not in (3, 4):
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    src = Path(sys.argv[1])
    dst = Path(sys.argv[2])
    seconds = float(sys.argv[3]) if len(sys.argv) == 4 else 28.0
    if not src.exists():
        print(f"Input not found: {src}", file=sys.stderr)
        sys.exit(1)
    trim(src, dst, seconds)


if __name__ == "__main__":
    main()
