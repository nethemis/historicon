#!/usr/bin/env python3
"""Create or update the Local Files source storage for a Label Studio project.

Sets `use_blob_urls=True` so that each audio file (.mp3) becomes a labeling task
with a URL to the audio, instead of Label Studio trying to parse it as JSON.

The storage is persisted in Label Studio's SQLite database, so this only needs
to be run once. It survives restarts.

Usage (direct SQLite mode — no API token or running server needed):
    uv run python label_studio/setup_storage.py --direct

Usage (API mode — requires a running server and API token):
    uv run python label_studio/setup_storage.py 3 http://localhost:8080 \
        --token YOUR_API_TOKEN --sync

Environment:
    LABEL_STUDIO_API_TOKEN — API token from Account Settings → Access Tokens
                             (only needed for API mode)
"""

import argparse
import json
import os
import sqlite3
import sys
import urllib.request
import urllib.error
from pathlib import Path

DEFAULT_PROJECT_ID = 3
DEFAULT_URL = "http://localhost:8080"
AUDIO_CLIPS_SUBDIR = "audio_clips"  # relative to LOCAL_FILES_DOCUMENT_ROOT
LABEL_STUDIO_DB = Path(__file__).resolve().parent / "label_studio.sqlite3"


def api_request(method: str, url: str, token: str, data: dict | None = None) -> dict:
    """Make an authenticated API request to Label Studio."""
    headers = {
        "Authorization": f"Token {token}",
        "Accept": "application/json",
        "Content-Type": "application/json",
    }
    body = json.dumps(data).encode("utf-8") if data else None
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        error_body = e.read().decode("utf-8", errors="replace")
        print(f"❌ HTTP {e.code}: {error_body}", file=sys.stderr)
        sys.exit(1)


def list_storages(base_url: str, token: str, project_id: int) -> list[dict]:
    """List all localfiles source storages for a project."""
    result = api_request(
        "GET",
        f"{base_url}/api/storages/localfiles?project={project_id}",
        token,
    )
    return result if isinstance(result, list) else []


def create_storage(base_url: str, token: str, project_id: int, path: str) -> dict:
    """Create a new localfiles source storage with use_blob_urls=True."""
    # The path must be absolute and a subdirectory of LOCAL_FILES_DOCUMENT_ROOT.
    # We use the audio_clips directory inside the label_studio folder.
    data = {
        "project": project_id,
        "title": "HistoriCon Audio Clips",
        "path": path,
        "use_blob_urls": True,
        "recursive_scan": True,
    }
    return api_request(
        "POST",
        f"{base_url}/api/storages/localfiles",
        token,
        data=data,
    )


def update_storage(base_url: str, token: str, storage_id: int, path: str) -> dict:
    """Update an existing localfiles storage to use_blob_urls=True."""
    data = {
        "use_blob_urls": True,
        "recursive_scan": True,
        "path": path,
    }
    return api_request(
        "PATCH",
        f"{base_url}/api/storages/localfiles/{storage_id}",
        token,
        data=data,
    )


def sync_storage(base_url: str, token: str, storage_id: int) -> dict:
    """Trigger a sync of the storage to import tasks."""
    return api_request(
        "POST",
        f"{base_url}/api/storages/localfiles/{storage_id}/sync",
        token,
    )


def fix_direct(project_id: int | None = None) -> None:
    """Fix storage settings directly in the SQLite database (no server needed).

    This is the simplest and most reliable method — it patches the database
    directly, so Label Studio doesn't need to be running. The change persists
    across restarts because it's stored in the database.
    """
    if not LABEL_STUDIO_DB.exists():
        print(f"❌ Database not found: {LABEL_STUDIO_DB}", file=sys.stderr)
        sys.exit(1)

    conn = sqlite3.connect(str(LABEL_STUDIO_DB))
    cursor = conn.cursor()

    # Query existing storages
    cursor.execute(
        """
        SELECT m.id, s.title, m.path, m.use_blob_urls, s.project_id
        FROM io_storages_localfilesmixin m
        JOIN io_storages_localfilesimportstorage s ON m.id = s.localfilesmixin_ptr_id
        """,
    )
    rows = cursor.fetchall()

    if not rows:
        print("⚠️  No localfiles storages found in the database.")
        print("   Create one via the Label Studio UI first, then re-run this script.")
        conn.close()
        return

    updated = 0
    for row in rows:
        storage_id, title, path, use_blob_urls, proj_id = row
        if project_id is not None and proj_id != project_id:
            continue
        status = "✅ already set" if use_blob_urls else "→ updating"
        print(f"   Storage #{storage_id}: {title}")
        print(f"      path:          {path}")
        print(f"      use_blob_urls: {use_blob_urls} {status}")

        if not use_blob_urls:
            cursor.execute(
                "UPDATE io_storages_localfilesmixin SET use_blob_urls = 1 WHERE id = ?",
                (storage_id,),
            )
            updated += 1
            print(f"      ✅ Updated to use_blob_urls=1")

    conn.commit()
    conn.close()

    if updated:
        print(f"\n✅ Updated {updated} storage(s) to use_blob_urls=True.")
    else:
        print(f"\n✅ All storages already had use_blob_urls=True (no changes needed).")
    print("   This persists in the database — it survives Label Studio restarts.")
    print(
        "\n   Next: restart Label Studio (if running) and click 'Sync' on the storage,"
    )
    print("   or run this script with --sync after starting the server.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "project_id",
        type=int,
        nargs="?",
        default=DEFAULT_PROJECT_ID,
        help=f"Label Studio project ID (default: {DEFAULT_PROJECT_ID})",
    )
    parser.add_argument(
        "base_url",
        nargs="?",
        default=DEFAULT_URL,
        help=f"Label Studio URL (default: {DEFAULT_URL})",
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("LABEL_STUDIO_API_TOKEN"),
        help="Label Studio API token (required for API mode, or set LABEL_STUDIO_API_TOKEN env var)",
    )
    parser.add_argument(
        "--path",
        default=None,
        help="Absolute path to audio clips directory (default: auto-detect)",
    )
    parser.add_argument(
        "--sync",
        action="store_true",
        help="Trigger a sync after creating/updating the storage (API mode only)",
    )
    parser.add_argument(
        "--direct",
        action="store_true",
        help="Fix directly in SQLite database (no server/token needed)",
    )
    args = parser.parse_args()

    # Direct SQLite mode — no server needed (default when no token)
    if args.direct or not args.token:
        print("🔧 Direct SQLite mode (no API token needed)")
        print(f"📁 Database: {LABEL_STUDIO_DB}\n")
        fix_direct(project_id=args.project_id)
        return

    # API mode — requires running server and token
    base_url = args.base_url.rstrip("/")
    project_id = args.project_id

    # Determine the absolute path for the audio_clips directory
    if args.path:
        audio_path = args.path
    else:
        label_studio_dir = Path(__file__).resolve().parent
        audio_path = str(label_studio_dir / AUDIO_CLIPS_SUBDIR)

    print(f"🔧 Label Studio: {base_url}")
    print(f"📋 Project ID:   {project_id}")
    print(f"📁 Audio path:   {audio_path}")
    print(f"🔑 use_blob_urls: True (each file becomes a task)")
    print()

    # Check if storage already exists
    storages = list_storages(base_url, args.token, project_id)
    print(f"📦 Found {len(storages)} existing localfiles storage(s)")

    if storages:
        # Update the first one
        storage = storages[0]
        storage_id = storage["id"]
        print(
            f"   → Updating storage #{storage_id}: {storage.get('title', '(untitled)')}"
        )
        updated = update_storage(base_url, args.token, storage_id, audio_path)
        print(f"   ✅ Updated: use_blob_urls={updated.get('use_blob_urls')}")
    else:
        # Create new storage
        print("   → Creating new storage...")
        created = create_storage(base_url, args.token, project_id, audio_path)
        storage_id = created["id"]
        print(
            f"   ✅ Created storage #{storage_id}: use_blob_urls={created.get('use_blob_urls')}"
        )

    if args.sync:
        print(f"\n🔄 Syncing storage #{storage_id}...")
        sync_storage(base_url, args.token, storage_id)
        print("   ✅ Sync started — check Label Studio UI for progress")

    print(f"\n🚀 Done! Storage #{storage_id} is configured with use_blob_urls=True.")
    print(
        "   This persists in Label Studio's database — no need to re-run after restarts."
    )
    if not args.sync:
        print(
            f"\n   To sync now: run this script again with --sync, or click 'Sync' in the UI:"
        )
        print(f"   {base_url}/projects/{project_id}/settings/storage")


if __name__ == "__main__":
    main()
