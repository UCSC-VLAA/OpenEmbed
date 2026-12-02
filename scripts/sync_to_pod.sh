#!/bin/bash
# Push named files from the local repo to every worker of a TPU pod.
#
# Code is edited LOCALLY and synced; it is never edited on the pod. Editing in place on 32
# hosts has no single source of truth -- a host that was unreachable during one edit silently
# runs a different version, and a 32-way sync that agrees with itself may still not be the
# version sitting in git.
#
# Tar + scp rather than rsync: rsync over `gcloud compute tpus tpu-vm ssh` needs a remote
# rsync and a working ssh multiplexer on all 32 hosts, and has been unreliable here.
#
#   bash scripts/sync_to_pod.sh <pod> <file> [file ...]
set -euo pipefail
POD="$1"; shift
Z="--zone=${ZONE:?set ZONE} --project=${PROJECT:?set PROJECT (your GCP project)}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAMP="/tmp/omni_sync_$$.tar.gz"

cd "$REPO"
for f in "$@"; do
    [ -f "$f" ] || { echo "!! no such local file: $f"; exit 1; }
done

# REFUSE TO SYNC UNDER A LIVE RUN. Replacing a .py file mid-run does not touch the modules a
# host has already imported, but a host that imports LATER picks up the new code — so the 32
# hosts stop agreeing, their XLA programs stop matching, and the pod aborts through the
# coordination service with no exception, no OOM, and nothing in any log that names the cause.
# That is exactly how the anchor_bins=8 arm died on 2026-08-07: the files landed 21 seconds
# after it started and it collapsed 25 minutes into the compile.
# FORCE_SYNC=1 overrides, for the case where the running job is knowingly being replaced.
if [ "${FORCE_SYNC:-0}" != "1" ]; then
    # `|| true`: grep exits 1 when it matches nothing, and under `set -euo pipefail` that
    # killed this script silently -- the guard refused to let anything through precisely when
    # the pod was idle and the sync was safe. Same failure shape as the other greps in this
    # repo: an empty result is a legitimate answer here, not an error.
    # Both entry points: the guard matched only the OLD stack's train_tpu.py, so from the
    # 2026-09 WeMM line onward it was inert -- it would have let a sync through under a live
    # trainer.py run, which is the exact failure it exists to prevent.
    LIVE=$(gcloud compute tpus tpu-vm ssh "$POD" $Z --worker=all \
           --command='echo "T$(ps -eo args | grep -cE "train_[t]pu\.py|traine[r]\.py")"' 2>/dev/null \
           | tr -d '\r' | grep -c '^T[1-9]' || true)
    if [ "${LIVE:-0}" -gt 0 ]; then
        echo "!! $LIVE host(s) of $POD are training -- not syncing."
        echo "   Stop them first, or set FORCE_SYNC=1 to sync anyway."
        exit 1
    fi
fi
tar czf "$STAMP" "$@"
echo ">>> packed $# files, $(wc -c < "$STAMP" | tr -d ' ') bytes -> $POD"

gcloud compute tpus tpu-vm scp "$STAMP" "$POD":/tmp/omni_sync.tar.gz \
    $Z --worker=all 2>&1 | grep -vE "Warning|^Using ssh|^SCP:" || true

# Verify by CONTENT, not by exit status: a scp that reports success on 30 of 32 hosts still
# leaves two hosts on the old code, and that is exactly the failure that is invisible until a
# collective disagrees hours later.
# Host count comes FROM THE POD. It was hardcoded to 32, so syncing a 64-host v6e-256
# reported "64/32" and refused -- a check that fails on success is worse than no check.
NHOST=$(gcloud compute tpus tpu-vm describe "$POD" $Z --format="value(networkEndpoints.len())" 2>/dev/null)
SUM=$(shasum -a 256 "$STAMP" | cut -c1-16)
OK=$(gcloud compute tpus tpu-vm ssh "$POD" $Z --worker=all \
     --command="cd \$HOME/OpenEmbed && tar xzf /tmp/omni_sync.tar.gz && \
                echo H\$(sha256sum /tmp/omni_sync.tar.gz | cut -c1-16)" \
     2>/dev/null | tr -d '\r' | grep -c "^H$SUM")
rm -f "$STAMP"
echo ">>> unpacked and verified: $OK/$NHOST hosts"
[ "$OK" -eq "$NHOST" ] || { echo "!! some hosts did not get the new code; do not start training"; exit 1; }
