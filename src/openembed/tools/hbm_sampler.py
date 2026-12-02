"""Sample TPU runtime HBM usage + duty cycle per chip from the tpu-info gRPC metrics (localhost:8431).

Runtime usage includes compiled-program workspaces (jax ``memory_stats()`` on TPU only counts argument/result buffers).
Run with the separate tpu-info venv:  tpuinfo_venv/bin/python hbm_sampler.py OUT.jsonl [PERIOD_S [PARENT_PID]]
Each line: {"t": unix, "hbm_gib": [per chip], "duty": [per chip]} or {"t": ..., "na": "<error>"} (no TPU process).
With PARENT_PID it exits once that process is no longer its parent: the trainer starts it in its own session, so
nothing else stops it when the trainer is SIGKILLed.
"""
import errno
import json
import os
import sys
import time


class Lines:
    """Append-only lines; a line that cannot be written because the disk is full is dropped (2026-09-28: the sampler
    died on its first failed write and the run went on without HBM readings). This script runs in the tpu-info venv,
    which does not have the repository on its path, hence its own few lines instead of openembed.diskfull."""

    def __init__(self, path: str):
        self.path, self.fd, self.dropped = path, None, 0

    def write(self, line: str) -> bool:
        try:
            if self.fd is None:
                self.fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
            os.write(self.fd, line.encode())
            return True
        except OSError as e:
            if e.errno not in (errno.ENOSPC, errno.EDQUOT):
                raise
            self.dropped += 1
            return False


def main():
    out = Lines(sys.argv[1])
    period = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
    parent = int(sys.argv[3]) if len(sys.argv) > 3 else None
    import grpc
    from tpu_info.proto import tpu_metric_service_pb2 as pb
    from tpu_info.proto import tpu_metric_service_pb2_grpc as pbg

    chan = grpc.secure_channel("localhost:8431", grpc.local_channel_credentials())
    cli = pbg.RuntimeMetricServiceStub(chan)

    def get(name, kind):
        r = cli.GetRuntimeMetric(pb.MetricRequest(metric_name=name), timeout=2.0)
        ms = sorted(r.metric.metrics, key=lambda m: m.attribute.value.int_attr)
        return [getattr(m.gauge, kind) for m in ms]

    while parent is None or os.getppid() == parent:
        t = time.time()
        try:
            u = get("tpu.runtime.hbm.memory.usage.bytes", "as_int")
            d = get("tpu.runtime.tensorcore.dutycycle.percent", "as_double")
            out.write(json.dumps({"t": round(t, 2), "hbm_gib": [round(x / 2 ** 30, 3) for x in u],
                                  "duty": [round(x, 1) for x in d]}) + "\n")
        except Exception as e:  # noqa: BLE001
            out.write(json.dumps({"t": round(t, 2), "na": type(e).__name__}) + "\n")
        time.sleep(period)


if __name__ == "__main__":
    main()
