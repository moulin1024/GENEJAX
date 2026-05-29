"""Launch a local multi-process JAX distributed job on CPU.

This is a developer smoke-test launcher for machines without Slurm or GPUs.
It starts N Python child processes on localhost and gives each process one or
more synthetic CPU devices via XLA_FLAGS before JAX is imported.
"""

from __future__ import annotations

import argparse
import os
import queue
import socket
import subprocess
import sys
import threading


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-n", "--num-processes", type=int, required=True)
    parser.add_argument(
        "--cpu-devices-per-process",
        type=int,
        default=1,
        help="Synthetic CPU devices exposed to each JAX process. Keep this at 1 to simulate one GPU per rank.",
    )
    parser.add_argument("--coordinator-host", default="127.0.0.1")
    parser.add_argument("--coordinator-port", type=int, default=0)
    parser.add_argument(
        "--no-force-cpu",
        action="store_true",
        help="Do not set JAX_PLATFORMS=cpu in child processes.",
    )
    parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="Command to run after '--', for example: -- python tools/jax_distributed_sanity.py",
    )
    args = parser.parse_args()
    if args.num_processes < 1:
        raise SystemExit("--num-processes must be positive")
    if args.cpu_devices_per_process < 1:
        raise SystemExit("--cpu-devices-per-process must be positive")
    if args.command and args.command[0] == "--":
        args.command = args.command[1:]
    if not args.command:
        raise SystemExit("missing command after '--'")
    return args


def main() -> int:
    args = parse_args()
    port = int(args.coordinator_port) if args.coordinator_port else _free_tcp_port(args.coordinator_host)
    coordinator = f"{args.coordinator_host}:{port}"
    processes: list[subprocess.Popen[str]] = []
    output_queue: queue.Queue[tuple[int, str | None]] = queue.Queue()

    print(
        "[local-jax] launching "
        f"{args.num_processes} processes coordinator={coordinator} "
        f"cpu_devices_per_process={args.cpu_devices_per_process}",
        flush=True,
    )
    try:
        for process_id in range(args.num_processes):
            env = _child_env(
                process_id=process_id,
                num_processes=args.num_processes,
                coordinator=coordinator,
                cpu_devices_per_process=args.cpu_devices_per_process,
                force_cpu=not args.no_force_cpu,
            )
            process = subprocess.Popen(
                args.command,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            processes.append(process)
            threading.Thread(
                target=_pump_output,
                args=(process_id, process, output_queue),
                daemon=True,
            ).start()

        finished = 0
        while finished < len(processes):
            process_id, line = output_queue.get()
            if line is None:
                finished += 1
                continue
            print(f"[rank {process_id}] {line}", end="", flush=True)

        return_codes = [process.wait() for process in processes]
        failed = [(index, code) for index, code in enumerate(return_codes) if code != 0]
        if failed:
            print(f"[local-jax] failed ranks: {failed}", file=sys.stderr, flush=True)
            return 1
        print("[local-jax] all ranks completed", flush=True)
        return 0
    except KeyboardInterrupt:
        print("[local-jax] interrupted; terminating children", file=sys.stderr, flush=True)
        for process in processes:
            process.terminate()
        return 130
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()


def _child_env(
    *,
    process_id: int,
    num_processes: int,
    coordinator: str,
    cpu_devices_per_process: int,
    force_cpu: bool,
) -> dict[str, str]:
    env = dict(os.environ)
    env["GENEJAX_JAX_NUM_PROCESSES"] = str(num_processes)
    env["GENEJAX_JAX_PROCESS_ID"] = str(process_id)
    env["GENEJAX_JAX_COORDINATOR_ADDRESS"] = coordinator
    env["GENEJAX_JAX_COORDINATOR_BIND_ADDRESS"] = coordinator
    env["XLA_FLAGS"] = _append_xla_flag(
        env.get("XLA_FLAGS", ""),
        f"--xla_force_host_platform_device_count={cpu_devices_per_process}",
    )
    if force_cpu:
        env["JAX_PLATFORMS"] = "cpu"
    return env


def _append_xla_flag(existing: str, flag: str) -> str:
    parts = [item for item in existing.split() if item]
    prefix = flag.split("=", maxsplit=1)[0]
    parts = [item for item in parts if not item.startswith(prefix)]
    parts.append(flag)
    return " ".join(parts)


def _free_tcp_port(host: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def _pump_output(
    process_id: int,
    process: subprocess.Popen[str],
    output_queue: queue.Queue[tuple[int, str | None]],
) -> None:
    assert process.stdout is not None
    for line in process.stdout:
        output_queue.put((process_id, line))
    output_queue.put((process_id, None))


if __name__ == "__main__":
    raise SystemExit(main())
