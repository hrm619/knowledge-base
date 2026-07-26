#!/usr/bin/env bash
# Periodic tar snapshot of ~/.knowledge-base/ (chroma + kb.db) — the only backup this
# corpus has today. Rebuilding chroma from scratch means re-spending real OpenAI embedding
# budget (463 known embedding failures already on record for this corpus), so this is cheap
# insurance against losing the store to disk failure or a bad rebuild.
#
# Usage: scripts/backup_corpus.sh [dest_dir]   (default: ~/.knowledge-base-backups)
# The destination must NOT be inside ~/.knowledge-base/ itself, or each run would archive
# every backup that came before it. No retention policy here — prune old snapshots by hand;
# the corpus is currently ~1GB, so tarballs are not small.
set -euo pipefail

SRC_DIR="$HOME/.knowledge-base"
DEST_DIR="${1:-$HOME/.knowledge-base-backups}"

if [ ! -d "$SRC_DIR" ]; then
  echo "No corpus at $SRC_DIR — nothing to back up." >&2
  exit 1
fi

mkdir -p "$DEST_DIR"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
DEST="$DEST_DIR/knowledge-base-$TIMESTAMP.tar.gz"

# Unlike VACUUM INTO, tar overwrites without complaint — so a same-second second run would
# silently replace the previous archive. Take the next free name instead: quietly destroying
# a backup is the one failure a backup script must not have.
SUFFIX=2
while [ -e "$DEST" ]; do
  DEST="$DEST_DIR/knowledge-base-$TIMESTAMP-$SUFFIX.tar.gz"
  SUFFIX=$((SUFFIX + 1))
done

tar -czf "$DEST" -C "$(dirname "$SRC_DIR")" "$(basename "$SRC_DIR")"
echo "Backed up $SRC_DIR -> $DEST"
