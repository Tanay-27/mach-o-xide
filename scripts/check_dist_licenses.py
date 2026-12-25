"""Fail unless every wheel / sdist given carries the license files.

Wheels must have, under .dist-info/licenses/: LICENSE (Apache-2.0) and NOTICE
(the project's), and cpp_demangle-LICENSE-MIT and cpp_demangle-LICENSE-APACHE
(the vendored, modified cpp_demangle's licence texts) and
libdemangle-swift-LICENSE-MIT (swift.rs ports libdemangle's swift.c); METADATA must list each
as License-File and declare Apache-2.0. An sdist must contain
vendor/cpp_demangle/LICENSE-{MIT,APACHE} and the same files under licenses/.

usage: python scripts/check_dist_licenses.py dist/*.whl dist/*.tar.gz
"""

import sys
import tarfile
import zipfile

REQUIRED = {
    "LICENSE": b"Apache License",
    "NOTICE": b"cpp_demangle",
    "cpp_demangle-LICENSE-MIT": b"Permission is hereby granted",
    "cpp_demangle-LICENSE-APACHE": b"Apache License",
    "libdemangle-swift-LICENSE-MIT": b"Copyright (c) 2015-2019 pancake",
}


def check_wheel(path: str) -> list[str]:
    errors = []
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        meta = next((n for n in names if n.endswith(".dist-info/METADATA")), None)
        metadata = z.read(meta).decode() if meta else ""
        for req, marker in REQUIRED.items():
            hits = [n for n in names if ".dist-info/licenses/" in n and n.endswith("/" + req)]
            if not hits:
                errors.append(f"{path}: no {req} under .dist-info/licenses/")
                continue
            if marker not in z.read(hits[0]):
                errors.append(f"{path}: {hits[0]} does not look like the expected text")
            if f"License-File: licenses/{req}" not in metadata:
                errors.append(f"{path}: METADATA has no License-File for {req}")
        if "License-Expression: Apache-2.0" not in metadata:
            errors.append(f"{path}: METADATA has no License-Expression: Apache-2.0")
    return errors


def check_sdist(path: str) -> list[str]:
    with tarfile.open(path) as t:
        names = t.getnames()
    errors = []
    for vendored in ("vendor/cpp_demangle/LICENSE-MIT", "vendor/cpp_demangle/LICENSE-APACHE",
                     "core/third_party/libdemangle-swift-LICENSE-MIT"):
        if not any(n.endswith("/" + vendored) for n in names):
            errors.append(f"{path}: no {vendored}")
    for req in REQUIRED:
        if not any(n.endswith("/licenses/" + req) for n in names):
            errors.append(f"{path}: no licenses/{req} (wheels built from it would lack it)")
    return errors


def main() -> int:
    paths = sys.argv[1:]
    if not paths:
        print("no distributions given", file=sys.stderr)
        return 2
    errors = []
    for p in paths:
        if p.endswith(".whl"):
            errors += check_wheel(p)
        elif p.endswith(".tar.gz"):
            errors += check_sdist(p)
        else:
            errors.append(f"{p}: not a .whl or .tar.gz")
    for e in errors:
        print(e, file=sys.stderr)
    if not errors:
        print(f"license files present in {len(paths)} distribution(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
