"""Fail-closed release inventory and packaged-file-set contracts."""

from __future__ import annotations

import hashlib
import importlib
import json
import subprocess
from pathlib import Path
from zipfile import ZipFile

import pytest

from migration.scripts import release_inventory
from migration.scripts.check_wheel_artifacts import (
    _inspect_wheel,
    _validated_wheel_filename,
    _verify_release_inventory,
)


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, text=True, capture_output=True
    ).stdout.strip()


def test_native_artifact_build_identity_is_exact_clean_head() -> None:
    native = importlib.import_module("adam_core._rust_native")
    root = Path(__file__).resolve().parents[3]
    assert native.build_identity() == (
        "0.8.1-rc.2",
        _git(root, "rev-parse", "HEAD"),
    )


def _inventory_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    repo = tmp_path / "repo"
    package = repo / "src/adam_core"
    (repo / "rust/example/src").mkdir(parents=True)
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("VALUE = 1\n")
    (package / "_version.py").write_text("__version__ = '0'\n")
    (repo / "rust/example/Cargo.toml").write_text(
        "[package]\nname='x'\nversion='0.1.0'\n"
    )
    (repo / "rust/example/src/lib.rs").write_text("pub fn value() -> u8 { 1 }\n")
    (repo / ".gitignore").write_text(
        "lib/\n*_ignored.py\n_version.py\n" "/src/adam_core/_release_inventory.json\n"
    )
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "initial")
    monkeypatch.setattr(release_inventory, "REPO_ROOT", repo)
    monkeypatch.setattr(release_inventory, "PACKAGE_ROOT", package)
    monkeypatch.setattr(
        release_inventory, "PACKAGED_INVENTORY", package / "_release_inventory.json"
    )
    return repo


def _write_inspectable_wheel(path: Path) -> None:
    python_files = {
        "adam_core/__init__.py": b"VALUE = 1\n",
        "adam_core/_version.py": b"__version__ = '0.8.0'\n",
    }
    inventory = {
        "format": release_inventory.FORMAT,
        "commit": "1" * 40,
        "digest": "2" * 64,
        "python_files": {
            name: hashlib.sha256(contents).hexdigest()
            for name, contents in python_files.items()
        },
    }
    with ZipFile(path, "w") as archive:
        for name, contents in python_files.items():
            archive.writestr(name, contents)
        archive.writestr(
            "adam_core/_release_inventory.json",
            json.dumps(inventory, sort_keys=True),
        )
        archive.writestr(
            "adam_core/_rust_native.cpython-312-aarch64-linux-gnu.so", b"ELF"
        )
        archive.writestr(
            "adam_core-0.8.0.dist-info/METADATA",
            "Metadata-Version: 2.4\nName: adam_core\nVersion: 0.8.0\n",
        )
        archive.writestr(
            "adam_core-0.8.0.dist-info/WHEEL",
            "Wheel-Version: 1.0\n"
            "Generator: focused-test\n"
            "Root-Is-Purelib: false\n"
            "Tag: cp312-cp312-manylinux_2_39_aarch64\n",
        )


@pytest.mark.parametrize(
    "mutated_name",
    [
        "Adam_Core-0.8.0-cp312-cp312-manylinux_2_39_aarch64.whl",
        "ADAM_CORE-0.8.0-cp312-cp312-manylinux_2_39_aarch64.whl",
        "adam_core-0.8.0-cp312-cp312-MANYLINUX_2_39_AARCH64.whl",
        "adam_core-0.8.0-cp312-cp311-manylinux_2_39_aarch64.whl",
        "adam_core-0.8.0-cp311-cp311-manylinux_2_39_aarch64.whl",
        "adam_core-0.8.0-cp312-cp312-manylinux_2_39_x86_64.whl",
        "adam_core-0.8.0-cp312-cp312-win_amd64.whl",
        "adam_core-0.8.0-cp312-cp312-cc873d7f.whl",
        "adam_core-0.8.0-cp312-cp312-manylinux_2_39_aarch64.zip.whl",
        "adam_core-0.8.0-1-cp312-cp312-manylinux_2_39_aarch64.whl",
        "adam_core-0.8.0-18e230cd-cp312-manylinux_2_39_aarch64.whl",
        "adam_kore-0.8.0-cp312-cp312-manylinux_2_39_aarch64.whl",
    ],
)
def test_wheel_checker_rejects_noncanonical_or_inconsistent_names(
    tmp_path: Path, mutated_name: str
) -> None:
    canonical = tmp_path / "adam_core-0.8.0-cp312-cp312-manylinux_2_39_aarch64.whl"
    _write_inspectable_wheel(canonical)
    name, version, tags = _validated_wheel_filename(canonical)
    assert (name, version) == ("adam-core", "0.8.0")
    assert {str(tag) for tag in tags} == {"cp312-cp312-manylinux_2_39_aarch64"}
    assert _inspect_wheel(canonical) == "0.8.0"

    mutated = tmp_path / mutated_name
    mutated.write_bytes(canonical.read_bytes())
    with pytest.raises(SystemExit):
        _inspect_wheel(mutated)


def test_wheel_checker_rejects_wrong_version(tmp_path: Path) -> None:
    canonical = tmp_path / "adam_core-0.8.0-cp312-cp312-manylinux_2_39_aarch64.whl"
    _write_inspectable_wheel(canonical)
    wrong_version = tmp_path / "adam_core-0.8.1-cp312-cp312-manylinux_2_39_aarch64.whl"
    wrong_version.write_bytes(canonical.read_bytes())
    with pytest.raises(SystemExit, match="filename version.*METADATA version"):
        _inspect_wheel(wrong_version)


def test_release_inventory_refuses_visible_and_ignored_package_python(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _inventory_repo(tmp_path, monkeypatch)
    generated_target = repo / "rust/example/target/generated/src/lib.rs"
    generated_target.parent.mkdir(parents=True)
    generated_target.write_text("pub fn generated() {}\n")
    first = release_inventory.create_release_inventory(nonce="1" * 64)
    assert first.commit == _git(repo, "rev-parse", "HEAD")
    assert first.environment()["ADAM_CORE_RELEASE_INVENTORY_NONCE"] == "1" * 64
    assert "adam_core/__init__.py" in first.python_files
    assert "adam_core/_version.py" in first.python_files
    assert "src/adam_core/_version.py" in first.tracked_files

    visible = repo / "src/adam_core/new.py"
    visible.write_text("VALUE = 2\n")
    with pytest.raises(RuntimeError, match="untracked package"):
        release_inventory.create_release_inventory(nonce="2" * 64)
    visible.unlink()

    ignored = repo / "src/adam_core/lib/override.py"
    ignored.parent.mkdir()
    ignored.write_text("VALUE = 3\n")
    with pytest.raises(RuntimeError, match="lib/override.py"):
        release_inventory.create_release_inventory(nonce="3" * 64)
    ignored.unlink()
    ignored.parent.rmdir()

    ignored_name = repo / "src/adam_core/model_ignored.py"
    ignored_name.write_text("VALUE = 4\n")
    with pytest.raises(RuntimeError, match="model_ignored.py"):
        release_inventory.create_release_inventory(nonce="4" * 64)


def test_wheel_checker_rejects_python_set_or_hash_outside_attestation(
    tmp_path: Path,
) -> None:
    wheel = tmp_path / "probe.whl"
    inventory = {
        "format": release_inventory.FORMAT,
        "commit": "1" * 40,
        "digest": "2" * 64,
        "python_files": {
            "adam_core/__init__.py": __import__("hashlib")
            .sha256(b"VALUE = 1\n")
            .hexdigest()
        },
    }
    with ZipFile(wheel, "w") as archive:
        archive.writestr("adam_core/__init__.py", b"VALUE = 1\n")
        archive.writestr(
            "adam_core/_release_inventory.json",
            json.dumps(inventory, sort_keys=True),
        )
    with ZipFile(wheel) as archive:
        _verify_release_inventory(archive, wheel)

    with ZipFile(wheel, "a") as archive:
        archive.writestr("adam_core/untracked.py", b"VALUE = 2\n")
    with ZipFile(wheel) as archive:
        with pytest.raises(SystemExit, match="unexpected=.*untracked.py"):
            _verify_release_inventory(archive, wheel)


def test_wheel_checker_requires_inventory_and_exact_attested_contents(
    tmp_path: Path,
) -> None:
    missing_inventory = tmp_path / "missing-inventory.whl"
    with ZipFile(missing_inventory, "w") as archive:
        archive.writestr("adam_core/__init__.py", b"VALUE = 1\n")
    with ZipFile(missing_inventory) as archive:
        with pytest.raises(
            SystemExit, match="missing adam_core/_release_inventory.json"
        ):
            _verify_release_inventory(archive, missing_inventory)

    bad_hash = tmp_path / "bad-hash.whl"
    inventory = {
        "format": release_inventory.FORMAT,
        "commit": "1" * 40,
        "digest": "2" * 64,
        "python_files": {"adam_core/__init__.py": "0" * 64},
    }
    with ZipFile(bad_hash, "w") as archive:
        archive.writestr("adam_core/__init__.py", b"VALUE = 1\n")
        archive.writestr(
            "adam_core/_release_inventory.json", json.dumps(inventory, sort_keys=True)
        )
    with ZipFile(bad_hash) as archive:
        with pytest.raises(SystemExit, match="does not match its attested digest"):
            _verify_release_inventory(archive, bad_hash)

    missing_python = tmp_path / "missing-python.whl"
    python_files = inventory["python_files"]
    assert isinstance(python_files, dict)
    python_files["adam_core/missing.py"] = "3" * 64
    with ZipFile(missing_python, "w") as archive:
        archive.writestr("adam_core/__init__.py", b"VALUE = 1\n")
        archive.writestr(
            "adam_core/_release_inventory.json", json.dumps(inventory, sort_keys=True)
        )
    with ZipFile(missing_python) as archive:
        with pytest.raises(SystemExit, match="missing=.*missing.py"):
            _verify_release_inventory(archive, missing_python)
