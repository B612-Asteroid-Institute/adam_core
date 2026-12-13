from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from migration.scripts import verify_ziglang_build_tool


def _stage_artifact(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    identity: tuple[str, str] = ("Linux", "x86_64"),
    filename: str = "ziglang-0.17.0-test.whl",
    content: bytes = b"audited zig bytes",
) -> Path:
    digest = hashlib.sha256(content).hexdigest()
    monkeypatch.setitem(
        verify_ziglang_build_tool.EXPECTED_ARTIFACTS,
        identity,
        (filename, digest),
    )
    artifact = tmp_path / filename
    artifact.write_bytes(content)
    return artifact


def test_supported_release_matrix_artifacts_are_exact() -> None:
    assert verify_ziglang_build_tool.EXPECTED_ARTIFACTS == {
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


def test_exact_artifact_passes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    artifact = _stage_artifact(tmp_path, monkeypatch)
    assert (
        verify_ziglang_build_tool.verify_artifact_directory(tmp_path, "Linux", "x86_64")
        == artifact
    )


@pytest.mark.parametrize("mutation", ["name", "digest", "extra"])
def test_artifact_substitution_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str
) -> None:
    artifact = _stage_artifact(tmp_path, monkeypatch)
    if mutation == "name":
        artifact.rename(tmp_path / "ziglang-0.17.0-substitute.whl")
    elif mutation == "digest":
        artifact.write_bytes(b"different bytes")
    else:
        (tmp_path / "ziglang-0.17.0-extra.whl").write_bytes(b"extra")
    with pytest.raises(ValueError):
        verify_ziglang_build_tool.verify_artifact_directory(tmp_path, "Linux", "x86_64")


def test_unsupported_platform_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unsupported Zig release-build platform"):
        verify_ziglang_build_tool.verify_artifact_directory(
            tmp_path, "Windows", "AMD64"
        )
