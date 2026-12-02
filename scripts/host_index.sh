#!/bin/bash
# Host index inside the JOB and the number of hosts of the job. SOURCED by scripts/train_multihost.sh; run
# directly it prints what it found.
#
# One slice (one TPU node): the index is the worker number of the hostname (...-w-<k>), the job has as many hosts
# as the slice. Several slices joined over the data-center network ("multislice": ONE queued resource created with
# --node-count=N; the slices cannot be joined afterwards): every slice has its own workers 0..7, so
#     HOSTIDX = slice * hosts_per_slice + k        N_HOSTS = slices * hosts_per_slice
# which is the number jax.distributed gives the process (jax/_src/clusters/cloud_tpu_cluster.py: process id =
# agent-worker-number + MEGASCALE_SLICE_ID * processes per slice). Without this two slices would write the same
# h<k> on GCS and the stage barrier would wait for 16 markers and see 8.
# Read from the VM's metadata: attribute tpu-env (lines  KEY: 'value' ; MEGASCALE_SLICE_ID, MEGASCALE_NUM_SLICES are
# there on a multislice node only) and worker-network-endpoints (one entry per host of the slice).
# MEGASCALE_SLICE_ID / MEGASCALE_NUM_SLICES in the ENVIRONMENT come before the metadata, as they do in JAX and in the
# TPU runtime: that is how slices that were created one by one are joined by hand (the launcher passes them; on GKE
# the scheduler injects the same variables into separately created slices).
# OPENEMBED_SLICE_ID / OPENEMBED_N_SLICES / OPENEMBED_HOSTS_PER_SLICE / N_HOSTS override everything.
md_attr() {
  curl -s -f -m 5 -H "Metadata-Flavor: Google" \
    "http://metadata.google.internal/computeMetadata/v1/instance/attributes/$1" 2>/dev/null
}
tpu_env() {   # value of one key of tpu-env, quotes removed; empty when the key is not there
  md_attr tpu-env | sed -n "s/^[[:space:]]*$1:[[:space:]]*'\{0,1\}\([^']*\)'\{0,1\}[[:space:]]*\$/\1/p" | head -n 1
}
WORKER=${TPU_WORKER_ID:-${OPENEMBED_WORKER:-$(hostname | sed -n 's/.*-w-\([0-9]*\)$/\1/p')}}   # 2026-11-02: a carved slice numbers its hosts itself (TPU_WORKER_ID, as on GKE)
SLICE_ID=${OPENEMBED_SLICE_ID:-${MEGASCALE_SLICE_ID:-$(tpu_env MEGASCALE_SLICE_ID)}}; SLICE_ID=${SLICE_ID:-0}
N_SLICES=${OPENEMBED_N_SLICES:-${MEGASCALE_NUM_SLICES:-$(tpu_env MEGASCALE_NUM_SLICES)}}; N_SLICES=${N_SLICES:-1}
HOSTS_PER_SLICE=${OPENEMBED_HOSTS_PER_SLICE:-$(md_attr worker-network-endpoints | tr ',' '\n' | grep -c .)}
case "$HOSTS_PER_SLICE" in ''|*[!0-9]*|0) HOSTS_PER_SLICE=8 ;; esac     # no metadata: the v5p-64 slice this was written on
if [ -n "$WORKER" ]; then HOSTIDX=$((SLICE_ID * HOSTS_PER_SLICE + WORKER)); else HOSTIDX=x; fi
N_HOSTS=${N_HOSTS:-$((N_SLICES * HOSTS_PER_SLICE))}
if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  echo "HOSTIDX=$HOSTIDX N_HOSTS=$N_HOSTS SLICE_ID=$SLICE_ID N_SLICES=$N_SLICES HOSTS_PER_SLICE=$HOSTS_PER_SLICE WORKER=${WORKER:-}"
fi
