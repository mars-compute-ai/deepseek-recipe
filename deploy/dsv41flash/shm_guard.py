"""Guards /dev/shm around the service inside the release container.

    python shm_guard.py preflight --min-gb 64
    python shm_guard.py snapshot --out <names before the start>
    python shm_guard.py watch --seen <names held> --interval 10      # runs until killed
    python shm_guard.py sample --seen <names held>                     # one sample, then exit
    python shm_guard.py cleanup --snapshot <names before the start> --seen <names held> [--dry-run]

The container usually runs with --ipc host, so /dev/shm is the node's and other services, the
node's root among them, keep their names there too. cleanup therefore unlinks a name only when
all of these hold: it appeared after the snapshot, a process of this container held it at some
sample (watch, or the sample taken at stop), it is owned by this user, and no process holds it
now. The container's PID namespace shows only its own processes, so do not run it with --pid host.
"""

import argparse
import os
import pathlib
import shutil
import sys
import time

SHM_ROOT = pathlib.Path("/dev/shm")
BYTES_PER_GB = 1 << 30


def list_held() -> set[str]:
    """The /dev/shm paths any visible process holds through a descriptor or a mapping."""
    set_held = set()
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            for fd in os.listdir(f"/proc/{entry}/fd"):
                try:
                    target = os.readlink(f"/proc/{entry}/fd/{fd}")
                except OSError:
                    continue
                if target.startswith(f"{SHM_ROOT}/"):
                    set_held.add(target.split(" (")[0])
            with open(f"/proc/{entry}/maps") as file:
                for line in file:
                    index = line.find(f"{SHM_ROOT}/")
                    if index >= 0:
                        set_held.add(line[index:].strip().split(" (")[0])
        except OSError:
            continue
    return set_held


def preflight(min_gb: float) -> int:
    """Exit 1 when /dev/shm has less room than the service needs."""
    free_gb = shutil.disk_usage(SHM_ROOT).free / BYTES_PER_GB
    if free_gb < min_gb:
        print(f"shm_guard: /dev/shm has {free_gb:.1f} GB free, under the {min_gb:g} GB a start needs; refusing to start", file=sys.stderr)
        return 1
    print(f"shm_guard: /dev/shm has {free_gb:.1f} GB free")
    return 0


def snapshot(out: pathlib.Path) -> int:
    """Write the names in /dev/shm now."""
    out.write_text("\n".join(sorted(os.listdir(SHM_ROOT))) + "\n")
    return 0


def sample(seen_path: pathlib.Path) -> int:
    """Add the names this container's processes hold now to the seen file."""
    set_seen = set(seen_path.read_text().split()) if seen_path.exists() else set()
    set_new = {pathlib.PurePosixPath(path).name for path in list_held()} - set_seen
    if set_new:
        with open(seen_path, "a") as file:
            file.write("".join(f"{name}\n" for name in sorted(set_new)))
    return 0


def watch(seen_path: pathlib.Path, interval_seconds: float) -> int:
    """Sample every interval until killed, so a rank that dies early still has its names recorded."""
    while True:
        sample(seen_path)
        time.sleep(interval_seconds)


def cleanup(snapshot_path: pathlib.Path, seen_path: pathlib.Path, is_dry_run: bool) -> int:
    """Unlink the names this container held that appeared since the snapshot, are this user's, and no process holds."""
    set_before = set(snapshot_path.read_text().split())
    set_seen = set(seen_path.read_text().split()) if seen_path.exists() else set()
    set_held = list_held()
    uid = os.getuid()
    num_removed = 0
    num_bytes = 0
    for name in sorted((set(os.listdir(SHM_ROOT)) & set_seen) - set_before):
        path = SHM_ROOT / name
        try:
            stat = path.stat()
        except OSError:
            continue
        if stat.st_uid != uid or str(path) in set_held:
            continue
        if not is_dry_run:
            try:
                path.unlink()
            except FileNotFoundError:
                continue
        num_removed += 1
        num_bytes += stat.st_size
    verb = "would unlink" if is_dry_run else "unlinked"
    print(f"shm_guard: {verb} {num_removed} names, {num_bytes / BYTES_PER_GB:.1f} GB")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="command", required=True)
    parser_preflight = subparsers.add_parser("preflight")
    parser_preflight.add_argument("--min-gb", type=float, default=64.0)
    parser_snapshot = subparsers.add_parser("snapshot")
    parser_snapshot.add_argument("--out", type=pathlib.Path, required=True)
    parser_sample = subparsers.add_parser("sample")
    parser_sample.add_argument("--seen", type=pathlib.Path, required=True)
    parser_watch = subparsers.add_parser("watch")
    parser_watch.add_argument("--seen", type=pathlib.Path, required=True)
    parser_watch.add_argument("--interval", type=float, default=10.0)
    parser_cleanup = subparsers.add_parser("cleanup")
    parser_cleanup.add_argument("--snapshot", type=pathlib.Path, required=True)
    parser_cleanup.add_argument("--seen", type=pathlib.Path, required=True)
    parser_cleanup.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.command == "preflight":
        return preflight(args.min_gb)
    if args.command == "snapshot":
        return snapshot(args.out)
    if args.command == "sample":
        return sample(args.seen)
    if args.command == "watch":
        return watch(args.seen, args.interval)
    return cleanup(args.snapshot, args.seen, args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
