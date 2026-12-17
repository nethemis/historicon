# Label Studio — Transcript Correction

Label Studio setup for correcting Greek podcast transcriptions. Each transcript segment becomes a labeling task with:

- **Audio clip** of the exact segment (pre-trimmed from the source audio)
- **Original transcription** displayed on the left (read-only)
- **Corrected transcription** text area on the right (pre-filled, editable in place)
- **Speaker field** (pre-filled, editable — diarization may have errors)
- **Status choices** (corrected / no changes needed / unclear audio / skip)

## Setup (one-time)

```bash
# Activate environment
se

# Install Label Studio (already done if pyproject.toml includes it)
uv add label-studio
```

## Prepare Tasks

Generate audio clips + tasks JSON from a transcript and its source audio:

```bash
# Default: episode 217
uv run python label_studio/prepare_tasks.py

# Or specify any episode
uv run python label_studio/prepare_tasks.py \
    transcripts_processed/EPISODE_NAME.txt \
    inputs/EPISODE_NAME.mp3
```

This produces:
- `label_studio/audio_clips/<episode_slug>/seg_NNN.mp3` — one clip per segment
- `label_studio/tasks.json` — Label Studio tasks JSON

## Start Label Studio

Label Studio needs `LOCAL_FILES_SERVING_ENABLED` to serve the audio clips, and `LOCAL_FILES_DOCUMENT_ROOT` pointing to the `label_studio/` directory.

```bash
LOCAL_FILES_SERVING_ENABLED=true \
LOCAL_FILES_DOCUMENT_ROOT=$(pwd)/label_studio \
uv run label-studio start \
    --label-config label_studio/labeling_config.xml \
    --data-dir label_studio/ \
    --port 8080 -b \
    --enable-legacy-api-token
```

Then open http://localhost:8080 in your browser.

## Share Remotely (zrok)

To let a small team (2-5 people) label remotely over the internet, use the persistent zrok tunnel:

```bash
./label_studio/start_sharing.sh
```

This exposes Label Studio at the permanent URL: **https://historiconlabel.share.zrok.io**

> **Important:** When sharing publicly, Label Studio must be started with `CSRF_TRUSTED_ORIGINS` and `HOST` set to the public URL, otherwise login fails with a CSRF error:
>
> ```bash
> LOCAL_FILES_SERVING_ENABLED=true \
> LOCAL_FILES_DOCUMENT_ROOT=$(pwd)/label_studio \
> CSRF_TRUSTED_ORIGINS=https://historiconlabel.share.zrok.io \
> CSRF_COOKIE_SECURE=1 \
> SESSION_COOKIE_SECURE=1 \
> HOST=https://historiconlabel.share.zrok.io \
> uv run label-studio start \
>     --label-config label_studio/labeling_config.xml \
>     --data-dir label_studio/ \
>     --port 8080 -b \
>     --enable-legacy-api-token
> ```

Create separate accounts for each team member via **Settings → Members → Add Member** — don't share your own login. Stop sharing anytime with Ctrl+C on the `start_sharing.sh` process; the reserved URL persists for next time.

**One-time zrok setup** (already done, documented here for reference):
```bash
brew install zrok
zrok enable
zrok reserve public http://localhost:8080 --unique-name historiconlabel
```

## Import Tasks

After starting Label Studio and creating an account:

1. Create a new project via the UI (or API)
2. Go to **Settings → Labeling Interface → Code**, paste the contents of `labeling_config.xml`
3. Go to **Data Import**, upload `tasks.json`
4. Click **Finish import** — 107 tasks will be loaded
5. Click **Label All Tasks** to start labeling

## Sync Audio Clips via Local Files Storage (Persistent)

Instead of manually importing `tasks.json`, you can sync the `audio_clips/` directory
directly. This creates one task per audio file automatically.

**One-time setup** (persists in Label Studio's database across restarts):

```bash
# Direct SQLite mode — no API token or running server needed
uv run python label_studio/setup_storage.py --direct
```

This sets `use_blob_urls=True` on all localfiles storages, which treats each `.mp3`
as a labeling task (instead of trying to parse it as JSON). The setting is stored in
Label Studio's SQLite database, so it survives restarts.

After running the fix, restart Label Studio and click **Sync** on the storage in
**Settings → Cloud Storage**, or use the API:

```bash
# Via API (requires token from Account Settings → Access Tokens):
curl -X POST http://localhost:8080/api/storages/localfiles/STORAGE_ID/sync \
    -H "Authorization: Token YOUR_API_TOKEN"
```

## Labeling Workflow

1. Open the project in your browser
2. Click **Label All Tasks** to start
3. For each task:
   - Play the audio segment
   - Read the original transcription on the left
   - Edit the corrected transcription on the right (pre-filled — just fix what's wrong)
   - Correct the speaker name if diarization was wrong
   - Select a status (corrected / no changes needed / unclear audio / skip)
4. Export results via Label Studio's Export button when done

## Files

| File | Description |
|------|-------------|
| `labeling_config.xml` | Label Studio XML interface config |
| `prepare_tasks.py` | Script: parse transcript → trim audio → generate tasks JSON |
| `audio_clips/` | Generated audio clips (gitignored) |
| `tasks.json` | Generated tasks JSON (gitignored) |