"""Build a versioned E2B template from the EHR Dockerfile and wheel."""

import argparse
import hashlib
from pathlib import Path

from e2b import Template, default_build_logger
from e2b.exceptions import TemplateNotFoundException

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel-dir", type=Path, default=ROOT / "dist")
    parser.add_argument("--base-mirror", help="Registry image serving the exact pinned digest")
    args = parser.parse_args()
    wheel_dir = args.wheel_dir.resolve()
    (wheel,) = wheel_dir.glob("*.whl")
    dockerfile = (ROOT / "Dockerfile.ehr-web-vm").read_text()
    version = hashlib.sha256(dockerfile.encode() + wheel.read_bytes()).hexdigest()
    tag = f"sha256-{version}"
    template_name = f"ehr-web-vm:{tag}"
    if args.base_mirror:
        first, rest = dockerfile.split("\n", 1)
        if not args.base_mirror.endswith("@" + first.split("@", 1)[1]):
            parser.error("base mirror must have the same pinned digest")
        dockerfile = f"FROM {args.base_mirror}\n{rest}"
    try:
        builds = Template.list_builds("ehr-web-vm", tags=[tag])
        if builds.has_next and (existing := builds.next_items()):
            template_id = Template.get_info("ehr-web-vm").template_id
            print(f"CHARCOT_EHR_VM_TEMPLATE={template_id}:{tag}")
            print(f"E2B build ID: {existing[0].build_id}")
            return
    except TemplateNotFoundException:
        pass
    info = Template.build(
        Template(file_context_path=wheel_dir).from_dockerfile(dockerfile),
        template_name,
        cpu_count=2,
        memory_mb=4096,
        on_build_logs=default_build_logger(),
    )
    print(f"CHARCOT_EHR_VM_TEMPLATE={info.template_id}:{tag}")
    print(f"E2B build ID: {info.build_id}")


if __name__ == "__main__":
    main()
