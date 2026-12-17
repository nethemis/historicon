#!/usr/bin/env bash
# Sync chroma_db and transcripts_processed to the production server,
# then restart the MCP server so it picks up the new index.
#
# Usage:
#   SERVER_HOST=1.2.3.4 SERVER_USER=deploy ./sync_to_server.sh
#
# Or set SERVER_HOST and SERVER_USER in your shell environment and just run:
#   ./sync_to_server.sh

set -euo pipefail

SERVER_HOST=${SERVER_HOST:?Set SERVER_HOST to the Hetzner VPS IP}
SERVER_USER=${SERVER_USER:-deploy}
REMOTE=~/historicon

echo "→ Syncing chroma_db/ to ${SERVER_USER}@${SERVER_HOST}:${REMOTE}/chroma_db/"
rsync -avz --delete chroma_db/ "${SERVER_USER}@${SERVER_HOST}:${REMOTE}/chroma_db/"

echo "→ Syncing transcripts_processed/ to ${SERVER_USER}@${SERVER_HOST}:${REMOTE}/transcripts_processed/"
rsync -avz transcripts_processed/ "${SERVER_USER}@${SERVER_HOST}:${REMOTE}/transcripts_processed/"

echo "→ Restarting mcp-server…"
ssh "${SERVER_USER}@${SERVER_HOST}" \
    "cd ${REMOTE} && docker compose -f docker-compose.prod.yml restart mcp-server"

echo "✓ Done."
