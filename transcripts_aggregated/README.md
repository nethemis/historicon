# Transcript Aggregation for NotebookLLM

Aggregate podcast transcripts into larger files for upload to NotebookLLM, which has a 50-file limit.

## Purpose

The HistoriCon podcast has 300+ episodes (and growing). NotebookLLM limits uploads to 50 files, so we aggregate transcripts into larger files while:
- Keeping multi-part series together (e.g., Mafia 4-part, Kissinger 3-part)
- Maintaining reproducible, deterministic output
- Supporting incremental updates when new episodes are added

## Usage

### Basic Aggregation

```bash
# Run aggregation (creates/updates transcripts_aggregated/)
uv run python scripts/aggregate_transcripts.py
```

### Preview Changes

```bash
# See what would happen without writing files
uv run python scripts/aggregate_transcripts.py --dry-run
```

### Check Status

```bash
# View current aggregation state
uv run python scripts/aggregate_transcripts.py --status
```

### Advanced Options

```bash
# Override default files per aggregate (default: 15)
uv run python scripts/aggregate_transcripts.py --files-per-aggregate 20

# Rebuild all aggregates from scratch (ignores existing manifest)
uv run python scripts/aggregate_transcripts.py --rebuild-all
```

## Configuration

Edit `AggregationConfig` in `scripts/aggregate_transcripts.py`:

- `files_per_aggregate`: Number of source files per aggregate (default: 15)
- `source_dir`: Source directory (default: `transcripts_processed`)
- `output_dir`: Output directory (default: `transcripts_aggregated`)
- `episode_separator`: Text between episodes (default: `\n\n=== END OF EPISODE ===\n\n`)

## Output

The script creates:

1. **`transcripts_aggregated/aggregate_XXX.txt`** - Aggregated transcript files
   - Each contains 15 source files (configurable)
   - Episodes separated by `=== END OF EPISODE ===`
   - Files are gitignored (can be regenerated)

2. **`transcripts_aggregated/manifest.json`** - Tracking manifest
   - Maps source files → aggregate files
   - Tracks creation/update timestamps
   - Enables incremental updates
   - **Committed to git** (for reproducibility)

## Incremental Updates

When you add new episodes:

1. Add new `.txt` files to `transcripts_processed/`
2. Run `uv run python scripts/aggregate_transcripts.py`
3. Script detects new files and appends to existing aggregates
4. Existing aggregates are preserved (not recreated)

Example:
```bash
# After adding 5 new episodes
uv run python scripts/aggregate_transcripts.py --dry-run
# Shows: "Aggregates to update: aggregate_021.txt: +5 files (6 → 11)"
uv run python scripts/aggregate_transcripts.py
# Updates manifest, appends to last aggregate
```

## Series Detection

The script automatically detects multi-part series using patterns:

- **Greek parts**: `(Μέρος Ά/Β/Γ/Δ)`, `_Μέρος_Ά_`
- **English parts**: `(Part 1/2/3/4)`, `_Part_1_of_2_`
- **Sequential**: `(1ο/2ο/3ο από X)`, numbered sequences (`217._`, `218._`, etc.)

Series are kept together as "atomic units" - they stay in the same aggregate even if it exceeds the file limit.

## Testing

```bash
# Run aggregation tests
uv run pytest tests/test_aggregate_transcripts.py -v

# Run with coverage
uv run pytest tests/test_aggregate_transcripts.py --cov=scripts/aggregate_transcripts
```

## Example Workflow

### Initial Setup

```bash
# 1. Run full pipeline to create transcripts
uv run ./run_pipeline.py

# 2. Aggregate transcripts for NotebookLLM
uv run python scripts/aggregate_transcripts.py

# 3. Upload aggregates to NotebookLLM
# Upload all files in transcripts_aggregated/*.txt (except manifest.json)
```

### Adding New Episodes (2 weeks later)

```bash
# 1. Download/transcribe new episodes
uv run python scripts/download_patreon.py
uv run python scripts/transcribe_deepgram.py
uv run python scripts/preprocess_transcripts.py

# 2. Check what will be aggregated
uv run python scripts/aggregate_transcripts.py --dry-run

# 3. Update aggregates
uv run python scripts/aggregate_transcripts.py

# 4. Upload updated aggregates to NotebookLLM
# Only the changed aggregate files need to be re-uploaded
```

## File Structure

```
transcripts_processed/          # Source files (300+ files)
  ├── episode_001.txt
  ├── episode_002.txt
  └── ...

transcripts_aggregated/         # Output (21 files for 300+ episodes)
  ├── aggregate_001.txt         # 15 episodes, ~1.2MB
  ├── aggregate_002.txt         # 15 episodes, ~1.2MB
  ├── ...
  ├── aggregate_021.txt         # 6 episodes, ~600KB
  └── manifest.json             # Tracking file (committed to git)
```

## Notes

- **UTF-8 encoding**: All files use UTF-8 for Greek text
- **Deterministic**: Same input = same output (alphabetical ordering)
- **Reproducible**: Manifest enables exact recreation of aggregates
- **Scalable**: Handles 300 → 1000+ files efficiently
- **Git-friendly**: Only manifest.json is committed, aggregates are gitignored

## Troubleshooting

### "No manifest found"
Run aggregation first: `uv run python scripts/aggregate_transcripts.py`

### Aggregates not updating
Check if new files are in `transcripts_processed/` and have unique names.

### Series not detected
Check filename patterns - series detection uses regex matching. Supported patterns:
- `(Μέρος Ά/Β/Γ/Δ)` or `(Part 1/2/3/4)`
- Numbered sequences: `217._Title`, `218._Title` (with similar titles)

### Too many/few aggregates
Adjust `--files-per-aggregate` parameter (default: 15).

## Future Enhancements

- [ ] Topic-based grouping (e.g., all "Best of" episodes together)
- [ ] Character count limits (in addition to file count)
- [ ] Automatic NotebookLLM upload via API
- [ ] Compression (ZIP aggregates for upload)
