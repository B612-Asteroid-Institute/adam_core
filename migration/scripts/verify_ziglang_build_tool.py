#!/usr/bin/env python3
"""Verify the exact Zig wheel used by the release-candidate matrix.

``ziglang==0.17.0`` is yanked because its PyPI upload omitted platforms that
adam-core does not build on. The four release-matrix platforms are present.
The unyanked ``0.17.0.post0`` republishes byte-identical non-metadata payloads
for these platforms, but this RC retains the exact 0.17.0 archives already
pinned and qualified. Moving to post0 is a future lock migration, not a
fallback. Fail closed on any changed or substituted wheel before installation.
"""

from __future__ import annotations

import argparse
import hashlib
import platform
from pathlib import Path

ZIGLANG_VERSION = "0.17.0"
EXPECTED_ARTIFACTS = {
    ("Linux", "x86_64"): (
        "ziglang-0.17.0-py3-none-manylinux_2_12_x86_64."
        "manylinux2010_x86_64.musllinux_1_1_x86_64.whl",
        "97079827064a7492cce5541ceb438ae8003ce1e54e399676da2d62fb7a5dc08b",
    ),
    ("Linux", "aarch64"): (
        "ziglang-0.17.0-py3-none-manylinux_2_17_aarch64."
        "manylinux2014_aarch64.musllinux_1_1_aarch64.whl",
        "d2804f94f54f7fcf8169f4b212a619ad688a4e2e6592e976f0cf2e58e2cd8af3",
    ),
    ("Darwin", "arm64"): (
        "ziglang-0.17.0-py3-none-macosx_13_0_arm64.whl",
        "87274af689c4128051b26c80f6f676757e0a81c2fdc137fd8b5679e928e4bc4f",
    ),
    ("Darwin", "x86_64"): (
        "ziglang-0.17.0-py3-none-macosx_13_0_x86_64.whl",
        "4d910f0e363ddb60a6b8ddb55235617797a8ccbcb6c5c7132a949d9f833eea42",
    ),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_artifact_directory(
    wheelhouse: Path,
    system: str | None = None,
    machine: str | None = None,
) -> Path:
    identity = (system or platform.system(), machine or platform.machine())
    if identity not in EXPECTED_ARTIFACTS:
        raise ValueError(f"unsupported Zig release-build platform: {identity!r}")
    expected_name, expected_digest = EXPECTED_ARTIFACTS[identity]
    wheels = sorted(wheelhouse.glob(f"ziglang-{ZIGLANG_VERSION}-*.whl"))
    if len(wheels) != 1:
        raise ValueError(
            f"expected one ziglang {ZIGLANG_VERSION} wheel, found {len(wheels)}"
        )
    wheel = wheels[0]
    if wheel.name != expected_name:
        raise ValueError(
            f"unexpected Zig wheel for {identity!r}: {wheel.name!r} != "
            f"{expected_name!r}"
        )
    actual_digest = sha256(wheel)
    if actual_digest != expected_digest:
        raise ValueError(
            f"Zig wheel digest mismatch: {actual_digest} != {expected_digest}"
        )
    return wheel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheelhouse", type=Path)
    args = parser.parse_args()
    wheel = verify_artifact_directory(args.wheelhouse.resolve())
    print(f"verified Zig release builder: {wheel.name} sha256={sha256(wheel)}")


if __name__ == "__main__":
    main()
