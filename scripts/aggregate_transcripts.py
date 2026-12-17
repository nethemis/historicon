#!/usr/bin/env python3
"""
Aggregate podcast transcripts for NotebookLLM upload.

Groups transcript files into aggregates of N files each, keeping multi-part
series together. Supports incremental updates via manifest tracking.

Usage:
    python scripts/aggregate_transcripts.py              # Run aggregation
    python scripts/aggregate_transcripts.py --dry-run    # Preview changes
    python scripts/aggregate_transcripts.py --status     # Show current state
    python scripts/aggregate_transcripts.py --rebuild-all  # Rebuild all aggregates
    python scripts/aggregate_transcripts.py --files-per-aggregate 20  # Override default
"""

import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


@dataclass
class AggregationConfig:
    """Configuration for transcript aggregation."""

    files_per_aggregate: int = 15
    source_dir: str = "transcripts_processed"
    output_dir: str = "transcripts_aggregated"
    manifest_path: str = "transcripts_aggregated/manifest.json"
    episode_separator: str = "\n\n=== END OF EPISODE ===\n\n"


@dataclass
class SeriesGroup:
    """Represents a multi-part series that should stay together."""

    name: str  # e.g., "Ιστορία_της_Μαφίας", "Χένρι_Κίσινγκερ"
    files: list[str] = field(default_factory=list)
    parts: list[tuple[int, str]] = field(
        default_factory=list
    )  # (part_number, filename)


@dataclass
class AggregateManifest:
    """Manifest tracking aggregation state."""

    version: int = 1
    created_at: str = ""
    updated_at: str = ""
    config: dict = field(default_factory=dict)
    aggregates: dict = field(default_factory=dict)
    unprocessed: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, manifest_path: str) -> Optional["AggregateManifest"]:
        """Load manifest from file if it exists."""
        path = Path(manifest_path)
        if not path.exists():
            return None

        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return cls(
                version=data.get("version", 1),
                created_at=data.get("created_at", ""),
                updated_at=data.get("updated_at", ""),
                config=data.get("config", {}),
                aggregates=data.get("aggregates", {}),
                unprocessed=data.get("unprocessed", []),
            )
        except (json.JSONDecodeError, KeyError) as e:
            print(f"⚠️  Warning: Could not load manifest: {e}")
            return None

    def save(self, manifest_path: str) -> None:
        """Save manifest to file."""
        self.updated_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

        # Ensure output directory exists
        Path(manifest_path).parent.mkdir(parents=True, exist_ok=True)

        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "version": self.version,
                    "created_at": self.created_at,
                    "updated_at": self.updated_at,
                    "config": self.config,
                    "aggregates": self.aggregates,
                    "unprocessed": self.unprocessed,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

        print(f"✅ Manifest saved to {manifest_path}")


class TranscriptAggregator:
    """Main aggregation logic."""

    # Patterns for detecting multi-part series
    SERIES_PATTERNS = [
        # Greek parts: (Μέρος Ά/Β/Γ/Δ) with optional text after
        re.compile(r"(.+?)_?\(Μέρος\s*([ΆΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ])(?:\)|_)"),
        # Greek parts with underscores: _Μέρος_Ά_ or _Μέρος_Β_
        re.compile(r"(.+?)_Μέρος_([ΆΒΓΔΕΖΗΘΙΚΛΜΝΞΟΠΡΣΤΥΦΧΨΩ])(?:_|\.txt)"),
        # English parts: (Part 1/2/3/4 of X) or (Part 1/2/3/4)
        re.compile(r"(.+?)_?\(Part\s*([\d]+)(?:\s*of\s*[\d]+)?\)"),
        # English parts with underscores: _Part_1_of_2_
        re.compile(r"(.+?)_Part_([\d]+)_of_([\d]+)(?:_|\.txt)"),
        # Sequential numbering: (1ο/2ο/3ο από X)
        re.compile(r"(.+?)_?\(([\d]+)ο\s+από\s+[\d]+\)"),
        # Sequential with underscores: (1ο_από_3)
        re.compile(r"(.+?)_?\(([\d]+)ο_από_([\d]+)\)"),
    ]

    def __init__(self, config: AggregationConfig):
        self.config = config
        self.manifest: Optional[AggregateManifest] = None
        self.source_files: set[str] = set()
        self.series_groups: dict[str, SeriesGroup] = {}

    def scan_source_files(self) -> set[str]:
        """Scan source directory for all transcript files."""
        source_path = Path(self.config.source_dir)
        if not source_path.exists():
            raise FileNotFoundError(
                f"Source directory not found: {self.config.source_dir}"
            )

        files = {f.name for f in source_path.glob("*.txt")}
        print(f"📁 Found {len(files)} transcript files in {self.config.source_dir}/")
        return files

    def detect_series_groups(self, filenames: list[str]) -> dict[str, SeriesGroup]:
        """Group multi-part series together."""
        groups: dict[str, SeriesGroup] = {}
        ungrouped: set[str] = set(filenames)

        for filename in filenames:
            # Try each pattern
            for pattern in self.SERIES_PATTERNS:
                match = pattern.match(filename)
                if match:
                    # Greek parts (parentheses)
                    if r"Μέρος\s*(" in pattern.pattern:
                        base_name = match.group(1)
                        part_str = match.group(2)
                        # Convert Greek numerals to numbers
                        greek_to_num = {"Ά": 1, "Β": 2, "Γ": 3, "Δ": 4, "Ε": 5}
                        part_num = greek_to_num.get(
                            part_str, int(part_str) if part_str.isdigit() else 0
                        )

                        if base_name not in groups:
                            groups[base_name] = SeriesGroup(name=base_name)
                        groups[base_name].files.append(filename)
                        groups[base_name].parts.append((part_num, filename))
                        ungrouped.discard(filename)
                        break

                    # Greek parts (underscores)
                    elif r"_Μέρος_" in pattern.pattern:
                        base_name = match.group(1)
                        part_str = match.group(2)
                        greek_to_num = {"Ά": 1, "Β": 2, "Γ": 3, "Δ": 4, "Ε": 5}
                        part_num = greek_to_num.get(part_str, 0)

                        if base_name not in groups:
                            groups[base_name] = SeriesGroup(name=base_name)
                        groups[base_name].files.append(filename)
                        groups[base_name].parts.append((part_num, filename))
                        ungrouped.discard(filename)
                        break

                    # English parts (parentheses)
                    elif r"Part\s*(" in pattern.pattern:
                        base_name = match.group(1)
                        part_num = int(match.group(2))

                        if base_name not in groups:
                            groups[base_name] = SeriesGroup(name=base_name)
                        groups[base_name].files.append(filename)
                        groups[base_name].parts.append((part_num, filename))
                        ungrouped.discard(filename)
                        break

                    # English parts (underscores)
                    elif r"_Part_" in pattern.pattern:
                        base_name = match.group(1)
                        part_num = int(match.group(2))

                        if base_name not in groups:
                            groups[base_name] = SeriesGroup(name=base_name)
                        groups[base_name].files.append(filename)
                        groups[base_name].parts.append((part_num, filename))
                        ungrouped.discard(filename)
                        break

                    # Sequential (1ο από X) - parentheses
                    elif r"ο\s+από" in pattern.pattern:
                        base_name = match.group(1)
                        part_num = int(match.group(2))

                        if base_name not in groups:
                            groups[base_name] = SeriesGroup(name=base_name)
                        groups[base_name].files.append(filename)
                        groups[base_name].parts.append((part_num, filename))
                        ungrouped.discard(filename)
                        break

                    # Sequential (1ο_από_X) - underscores
                    elif r"ο_από" in pattern.pattern:
                        base_name = match.group(1)
                        part_num = int(match.group(2))

                        if base_name not in groups:
                            groups[base_name] = SeriesGroup(name=base_name)
                        groups[base_name].files.append(filename)
                        groups[base_name].parts.append((part_num, filename))
                        ungrouped.discard(filename)
                        break

        # Sort parts within each group and filter out single-part groups
        for group in list(groups.values()):
            group.parts.sort(key=lambda x: x[0])
            group.files = [f for _, f in group.parts]
            if len(group.files) < 2:
                # Remove single-part "groups" (false positives)
                del groups[group.name]
                ungrouped.add(group.files[0])

        # Detect numbered sequences (e.g., 217-220 Mafia series)
        numbered_eps = []
        for filename in list(ungrouped):
            match = re.match(r"^(\d+)\._(.+?)\.txt$", filename)
            if match:
                num = int(match.group(1))
                title = match.group(2)
                numbered_eps.append((num, filename, title))

        # Group consecutive numbered episodes with similar titles
        if len(numbered_eps) >= 2:
            numbered_eps.sort(key=lambda x: x[0])
            i = 0
            while i < len(numbered_eps):
                num, filename, title = numbered_eps[i]
                if filename not in ungrouped:
                    i += 1
                    continue

                # Look for consecutive episodes with similar title
                sequence = [(num, filename)]
                j = i + 1
                while j < len(numbered_eps):
                    next_num, next_file, next_title = numbered_eps[j]
                    # Check if consecutive number and similar title
                    if next_num == num + len(sequence):
                        # More sophisticated title similarity check
                        if self._titles_similar_for_series(title, next_title):
                            sequence.append((next_num, next_file))
                            j += 1
                        else:
                            break
                    else:
                        break

                if len(sequence) >= 2:
                    # Use common title prefix as group name
                    # Extract titles from the sequence (we stored them in numbered_eps)
                    seq_titles = []
                    for seq_num, seq_file in sequence:
                        for ne_num, ne_file, ne_title in numbered_eps:
                            if ne_file == seq_file:
                                seq_titles.append(ne_title)
                                break

                    common_prefix = self._extract_common_prefix(seq_titles)
                    group_name = (
                        f"NUMSEQ_{common_prefix}"
                        if common_prefix
                        else f"NUMSEQ_{title.split('_')[0]}"
                    )
                    groups[group_name] = SeriesGroup(
                        name=group_name, files=[f for _, f in sequence]
                    )
                    for _, f in sequence:
                        ungrouped.discard(f)

                i += 1

        print(f"📺 Detected {len(groups)} multi-part series/groups")
        for name, group in groups.items():
            print(f"   • {name}: {len(group.files)} parts")

        return groups

    def _titles_similar_for_series(self, title1: str, title2: str) -> bool:
        """Check if two episode titles belong to the same series."""
        # Split by common separators
        words1 = set(re.split(r"[_\s()]+", title1.lower()))
        words2 = set(re.split(r"[_\s()]+", title2.lower()))

        # Remove common words and numbers
        stop_words = {
            "the",
            "o",
            "i",
            "kai",
            "part",
            "meros",
            "apo",
            "se",
            "me",
            "feat",
            "guest",
            "ton",
            "tis",
            "tou",
            "sto",
            "stin",
            "me",
            "gia",
            "apo",
            "pos",
            "oti",
        }
        words1 -= stop_words
        words2 -= stop_words

        # Remove pure numbers (episode numbers, years, etc.)
        words1 = {w for w in words1 if not w.isdigit()}
        words2 = {w for w in words2 if not w.isdigit()}

        # Check for significant overlap
        if not words1 or not words2:
            return False

        overlap = len(words1 & words2)
        total = len(words1 | words2)

        # Require at least 2 common words or 60% overlap
        return overlap >= 2 or (overlap / total > 0.6 if total > 0 else False)

    def _extract_common_prefix(self, titles: list[str]) -> str:
        """Extract common prefix from a list of titles."""
        if not titles:
            return ""

        # Split all titles into words
        title_words = [re.split(r"[_\s]+", t) for t in titles]

        # Find common prefix words
        common = []
        min_len = min(len(tw) for tw in title_words)

        for i in range(min_len):
            word = title_words[0][i]
            if all(tw[i] == word for tw in title_words):
                # Skip common articles/prepositions
                if word.lower() in {
                    "o",
                    "i",
                    "to",
                    "ta",
                    "tis",
                    "tou",
                    "ton",
                    "me",
                    "kai",
                }:
                    continue
                common.append(word)
            else:
                break

        return "_".join(common[:3])  # Return up to 3 words

        # Check overlap
        if not words1 or not words2:
            return False

        overlap = len(words1 & words2)
        total = len(words1 | words2)
        return overlap / total > 0.5 if total > 0 else False

    def aggregate_files(self, dry_run: bool = False, rebuild_all: bool = False) -> None:
        """Main aggregation logic."""
        # Scan source files
        self.source_files = self.scan_source_files()

        # Detect series groups
        self.series_groups = self.detect_series_groups(list(self.source_files))

        # Load existing manifest
        if not rebuild_all:
            self.manifest = AggregateManifest.load(self.config.manifest_path)
        else:
            print("🔄 Rebuilding all aggregates (ignoring existing manifest)")
            self.manifest = None

        if self.manifest is None:
            # Fresh start
            self.manifest = AggregateManifest(
                created_at=datetime.now(timezone.utc)
                .isoformat()
                .replace("+00:00", "Z"),
                config={
                    "files_per_aggregate": self.config.files_per_aggregate,
                    "source_dir": self.config.source_dir,
                },
            )
            files_to_aggregate = self._get_aggregation_units()
        else:
            # Incremental update
            already_aggregated = set()
            for agg_data in self.manifest.aggregates.values():
                already_aggregated.update(agg_data.get("files", []))

            new_files = self.source_files - already_aggregated
            print(f"📊 Already aggregated: {len(already_aggregated)} files")
            print(f"🆕 New files to aggregate: {len(new_files)}")

            if not new_files:
                print("✅ All files already aggregated. Nothing to do.")
                return

            # Get existing aggregates with room
            files_to_aggregate = self._get_aggregation_units(new_files)

        if dry_run:
            print("\n🔍 DRY RUN - No files will be written\n")
            self._simulate_aggregation(files_to_aggregate)
        else:
            self._perform_aggregation(files_to_aggregate)

    def _get_aggregation_units(
        self, files: Optional[set[str]] = None
    ) -> list[list[str]]:
        """
        Get list of file groups to aggregate.
        Each group is either a series (multiple files) or single file.
        """
        if files is None:
            files = self.source_files

        units = []
        used_files = set()

        # First, add series groups (atomic units)
        for group in self.series_groups.values():
            if all(f in files for f in group.files):
                units.append(group.files.copy())
                used_files.update(group.files)

        # Then, add remaining single files
        remaining = sorted(files - used_files)
        for filename in remaining:
            units.append([filename])

        return units

    def _simulate_aggregation(self, units: list[list[str]]) -> None:
        """Simulate aggregation and show what would happen."""
        # Load existing aggregates
        existing_aggs = {}
        if self.manifest and self.manifest.aggregates:
            for agg_name, agg_data in self.manifest.aggregates.items():
                file_count = len(agg_data.get("files", []))
                existing_aggs[agg_name] = file_count

        print(f"Current aggregates: {len(existing_aggs)}")
        print(f"Units to aggregate: {len(units)}")
        print(f"Files per aggregate: {self.config.files_per_aggregate}\n")

        # Fill existing aggregates first
        units_queue = units.copy()
        aggregates_to_update = []

        for agg_name, file_count in sorted(existing_aggs.items()):
            if file_count < self.config.files_per_aggregate and units_queue:
                room = self.config.files_per_aggregate - file_count
                to_add = []
                while room > 0 and units_queue:
                    unit = units_queue.pop(0)
                    to_add.append(unit)
                    room -= len(unit)
                aggregates_to_update.append((agg_name, to_add))

        # Create new aggregates for remaining units
        new_aggregates = []
        current_agg = []
        current_count = 0
        agg_num = len(existing_aggs) + 1

        for unit in units_queue:
            if (
                current_count + len(unit) > self.config.files_per_aggregate
                and current_agg
            ):
                # Start new aggregate
                new_aggregates.append(current_agg)
                current_agg = []
                current_count = 0
                agg_num += 1

            current_agg.extend(unit)
            current_count += len(unit)

        if current_agg:
            new_aggregates.append(current_agg)

        # Report
        if aggregates_to_update:
            print("📝 Aggregates to update:")
            for agg_name, units_to_add in aggregates_to_update:
                files_to_add = sum(len(u) for u in units_to_add)
                old_count = existing_aggs[agg_name]
                print(
                    f"   • {agg_name}: +{files_to_add} files ({old_count} → {old_count + files_to_add})"
                )

        if new_aggregates:
            print(f"\n📄 New aggregates to create: {len(new_aggregates)}")
            for i, agg_files in enumerate(new_aggregates):
                print(
                    f"   • aggregate_{len(existing_aggs) + i + 1:03d}.txt: {len(agg_files)} files"
                )

        total_new_files = sum(len(u) for u in units)
        print(f"\n📊 Summary:")
        print(f"   Total new files: {total_new_files}")
        print(f"   Aggregates to update: {len(aggregates_to_update)}")
        print(f"   New aggregates: {len(new_aggregates)}")

    def _perform_aggregation(self, units: list[list[str]]) -> None:
        """Actually perform the aggregation."""
        # Load existing aggregates
        existing_aggs = {}
        if self.manifest and self.manifest.aggregates:
            for agg_name, agg_data in self.manifest.aggregates.items():
                existing_aggs[agg_name] = agg_data.get("files", [])

        # Fill existing aggregates first
        units_queue = units.copy()

        for agg_name in sorted(existing_aggs.keys()):
            current_files = existing_aggs[agg_name]
            current_count = len(current_files)

            if current_count < self.config.files_per_aggregate and units_queue:
                room = self.config.files_per_aggregate - current_count
                files_to_add = []
                while room > 0 and units_queue:
                    unit = units_queue.pop(0)
                    files_to_add.extend(unit)
                    room -= len(unit)

                # Write updated aggregate
                all_files = current_files + files_to_add
                self._write_aggregate(agg_name, all_files)

                # Update manifest
                self.manifest.aggregates[agg_name]["files"] = all_files
                self.manifest.aggregates[agg_name]["file_count"] = len(all_files)

        # Create new aggregates for remaining units
        current_agg = []
        agg_num = len(existing_aggs) + 1

        for unit in units_queue:
            if (
                len(current_agg) + len(unit) > self.config.files_per_aggregate
                and current_agg
            ):
                # Write current aggregate
                agg_name = f"aggregate_{agg_num:03d}.txt"
                self._write_aggregate(agg_name, current_agg)

                # Update manifest
                self.manifest.aggregates[agg_name] = {
                    "files": current_agg,
                    "created_at": datetime.now(timezone.utc)
                    .isoformat()
                    .replace("+00:00", "Z"),
                    "file_count": len(current_agg),
                }

                current_agg = []
                agg_num += 1

            current_agg.extend(unit)

        # Write last aggregate
        if current_agg:
            agg_name = f"aggregate_{agg_num:03d}.txt"
            self._write_aggregate(agg_name, current_agg)

            self.manifest.aggregates[agg_name] = {
                "files": current_agg,
                "created_at": datetime.now(timezone.utc)
                .isoformat()
                .replace("+00:00", "Z"),
                "file_count": len(current_agg),
            }

        # Save manifest
        self.manifest.save(self.config.manifest_path)

        # Summary
        print(f"\n✅ Aggregation complete!")
        print(f"   Total aggregates: {len(self.manifest.aggregates)}")
        print(
            f"   Total files aggregated: {sum(a['file_count'] for a in self.manifest.aggregates.values())}"
        )

    def _write_aggregate(self, agg_name: str, source_files: list[str]) -> None:
        """Write an aggregate file."""
        output_path = Path(self.config.output_dir) / agg_name
        output_path.parent.mkdir(parents=True, exist_ok=True)

        source_dir = Path(self.config.source_dir)
        total_lines = 0

        with open(output_path, "w", encoding="utf-8") as outfile:
            for i, filename in enumerate(source_files):
                source_path = source_dir / filename
                if not source_path.exists():
                    print(f"⚠️  Warning: Source file not found: {filename}")
                    continue

                with open(source_path, "r", encoding="utf-8") as infile:
                    content = infile.read()
                    total_lines += content.count("\n")
                    outfile.write(content)

                # Add separator between episodes (but not after the last one)
                if i < len(source_files) - 1:
                    outfile.write(self.config.episode_separator)

        print(f"📄 Created {agg_name}: {len(source_files)} files, {total_lines} lines")

    def show_status(self) -> None:
        """Show current aggregation status."""
        manifest = AggregateManifest.load(self.config.manifest_path)

        if manifest is None:
            print("❌ No manifest found. Run aggregation first.")
            return

        print(f"📊 Aggregation Status")
        print(f"   Created: {manifest.created_at}")
        print(f"   Updated: {manifest.updated_at}")
        print(
            f"   Files per aggregate: {manifest.config.get('files_per_aggregate', 'N/A')}"
        )
        print(f"   Total aggregates: {len(manifest.aggregates)}")
        print(
            f"   Total files: {sum(a['file_count'] for a in manifest.aggregates.values())}"
        )

        # Show aggregates sorted by name
        print(f"\n📁 Aggregates:")
        for agg_name in sorted(manifest.aggregates.keys()):
            agg_data = manifest.aggregates[agg_name]
            file_count = agg_data.get("file_count", 0)
            print(f"   • {agg_name}: {file_count} files")


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Aggregate podcast transcripts for NotebookLLM",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Preview changes without writing files"
    )
    parser.add_argument(
        "--rebuild-all",
        action="store_true",
        help="Ignore existing manifest and rebuild all aggregates",
    )
    parser.add_argument(
        "--status", action="store_true", help="Show current aggregation status"
    )
    parser.add_argument(
        "--files-per-aggregate",
        type=int,
        default=15,
        help="Number of files per aggregate (default: 15)",
    )

    args = parser.parse_args()

    # Create config
    config = AggregationConfig(files_per_aggregate=args.files_per_aggregate)

    # Create aggregator
    aggregator = TranscriptAggregator(config)

    try:
        if args.status:
            aggregator.show_status()
        else:
            aggregator.aggregate_files(
                dry_run=args.dry_run, rebuild_all=args.rebuild_all
            )
    except Exception as e:
        print(f"❌ Error: {e}")
        raise


if __name__ == "__main__":
    main()
