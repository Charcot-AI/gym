"""Register an existing digest-pinned EHR image as a Daytona Linux VM image snapshot."""

import argparse
import re

from daytona import CreateSnapshotParams, Daytona, DaytonaNotFoundError, Resources, SandboxClass
from daytona_api_client import SnapshotState


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--image", help="Registry reference built from Dockerfile.ehr-web-vm")
    actions.add_argument("--delete", metavar="SNAPSHOT")
    args = parser.parse_args()
    client = Daytona()
    if args.delete:
        client.snapshot.delete(args.delete)
        return

    match = re.fullmatch(r"[^@\s]+@sha256:([0-9a-f]{64})", args.image)
    if match is None:
        parser.error("--image must be an immutable registry reference")
    name = f"charcot-ehr-vm-{match[1][:24]}"
    try:
        snapshot = client.snapshot.get(name)
    except DaytonaNotFoundError:
        snapshot = client.snapshot.create(
            CreateSnapshotParams(
                name=name,
                image=args.image,
                entrypoint=["sleep", "infinity"],
                resources=Resources(cpu=2, memory=4, disk=10),
                sandbox_class=SandboxClass.LINUX_VM,
            ),
            timeout=900,
        )
    if snapshot.state != SnapshotState.ACTIVE:
        parser.exit(1, f"Daytona snapshot {name} is not active (state: {snapshot.state}).\n")
    print(f"CHARCOT_EHR_DAYTONA_SNAPSHOT={name}", flush=True)


if __name__ == "__main__":
    main()
