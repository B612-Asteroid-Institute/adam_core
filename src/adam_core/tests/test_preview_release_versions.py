from __future__ import annotations

import hashlib
import importlib.util
import shutil
import tomllib
from pathlib import Path

import pytest

from migration.scripts import (
    check_pdm_ci_scripts,
    develop_downstream_adam_assist,
    verify_preview_versions,
)
from migration.scripts.clean_room_artifact_smoke import _validate_runtime_versions

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "migration" / "scripts" / "write_maturin_version.py"
SPEC = importlib.util.spec_from_file_location("write_maturin_version", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


@pytest.mark.parametrize(
    ("cargo", "python"),
    [
        ("0.5.6", "0.5.6"),
        ("0.5.6-alpha.1", "0.5.6a1"),
        ("0.5.6-beta.2", "0.5.6b2"),
        ("0.5.6-rc.1", "0.5.6rc1"),
        ("0.5.6-rc.2", "0.5.6rc2"),
        ("0.5.6-rc.3", "0.5.6rc3"),
        ("0.5.6-rc.4", "0.5.6rc4"),
        ("0.5.6-rc.5", "0.5.6rc5"),
        ("0.5.6-rc.6", "0.5.6rc6"),
        ("0.5.7", "0.5.7"),
        ("0.5.8", "0.5.8"),
        ("0.6.0", "0.6.0"),
        ("0.7.0", "0.7.0"),
        ("0.8.0", "0.8.0"),
        ("0.8.1-rc.2", "0.8.1rc2"),
        ("0.9.0-rc.1", "0.9.0rc1"),
    ],
)
def test_cargo_version_to_pep440(cargo: str, python: str) -> None:
    assert MODULE.cargo_version_to_pep440(cargo) == python


@pytest.mark.parametrize(
    "version",
    ["0.5", "0.5.6-preview.1", "0.5.6-rc", "0.5.6-rc.01", "0.5.6+local"],
)
def test_cargo_version_to_pep440_rejects_unsupported_forms(version: str) -> None:
    with pytest.raises(ValueError):
        MODULE.cargo_version_to_pep440(version)


def test_python_tag_validation_uses_the_python_release_line() -> None:
    assert MODULE._python_version_tag_glob("0.8.0") == "v0.8.*"


def test_stable_release_versions_align_python_and_public_rust_crates() -> None:
    verify_preview_versions.verify(ROOT, "0.9.0", "0.9.0", "stable")
    with pytest.raises(ValueError, match="Python version is not a prerelease"):
        verify_preview_versions.verify(ROOT, "0.9.0", "0.9.0", "preview")


def test_runtime_versions_must_match_distribution_metadata() -> None:
    versions = {"adam-core": "0.8.0", "adam-assist": "0.5.0"}
    assert _validate_runtime_versions(versions, versions.copy()) == versions

    with pytest.raises(AssertionError, match="runtime package version mismatch"):
        _validate_runtime_versions(
            versions,
            {"adam-core": "0.0.0dev0", "adam-assist": "0.5.0"},
        )


def test_release_matrix_generates_and_inspects_runtime_version() -> None:
    workflow = (
        ROOT / ".github/workflows/release-candidate-wheel-matrix.yml"
    ).read_text()
    builder = "python migration/scripts/build_release_wheel.py"
    inspector = "python migration/scripts/check_wheel_artifacts.py"
    acceptance = "python migration/scripts/run_core_wheel_acceptance.py"

    assert workflow.count(builder) == 2
    assert (
        workflow.index(builder) < workflow.index(acceptance) < workflow.index(inspector)
    )
    assert "python migration/scripts/write_maturin_version.py" not in workflow
    assert "adam_assist_ref:" not in workflow
    assert "ADAM_ASSIST_REF" not in workflow
    assert "adam-assist" not in workflow
    assert "adam_assist" not in workflow
    assert 'PYTHON_PREVIEW_VERSION: "0.9.0"' in workflow
    assert workflow.count('python-version: ["3.11", "3.12", "3.13", "3.14"]') == 1
    assert workflow.count("Run Core wheel acceptance") == 1
    assert "Run CPython 3.14 Core-only wheel acceptance" not in workflow
    assert workflow.count(acceptance) == 1
    assert '--expected-python "${{ matrix.python-version }}"' in workflow
    assert '--expected-system "${{ matrix.platform.system }}"' in workflow
    assert '--expected-wheel-tag "${{ matrix.platform.wheel_tag }}"' in workflow
    assert "<<'PY'" not in workflow
    assert "python - <<" not in workflow

    header = workflow.split("\njobs:", 1)[0]
    assert header == check_pdm_ci_scripts.EXPECTED_RELEASE_WORKFLOW_HEADER
    assert (
        check_pdm_ci_scripts._nonpublishing_workflow_security_failures(
            "release workflow", workflow
        )
        == []
    )
    assert header.count('  ADAM_CORE_RELEASE_BUILD: "1"') == 1
    assert header.count("  ADAM_CORE_BUILD_COMMIT: ${{ github.sha }}") == 1

    artifact_acceptance = workflow.split("  artifact-acceptance:", 1)[1].split(
        "  extended-coverage:", 1
    )[0]
    extended_coverage = workflow.split("  extended-coverage:", 1)[1]
    extended_header = extended_coverage.split("\n    steps:", 1)[0]
    trigger = workflow.split("\npermissions:", 1)[0]
    extended_input = trigger.split("      run_extended_coverage:\n", 1)[1]
    assert extended_input.count("        required: false") == 1
    assert extended_input.count("        type: boolean") == 1
    assert extended_input.count("        default: false") == 1
    assert "continue-on-error:" not in artifact_acceptance
    assert workflow.count("continue-on-error:") == 1
    assert extended_header.count("    continue-on-error: true") == 1
    assert extended_header.count("    needs: artifact-acceptance") == 1
    assert extended_header.count("    if: ${{ inputs.run_extended_coverage }}") == 1
    assert "adam-assist" not in extended_coverage
    assert "adam_assist" not in extended_coverage
    assert "assist-rust-develop" not in extended_coverage
    assert (
        "env -u ADAM_CORE_RELEASE_BUILD -u ADAM_CORE_BUILD_COMMIT "
        "pdm install -G test" in " ".join(extended_coverage.split())
    )
    for check in (
        "cargo test -p adam_core_rs_kernel_data -- --ignored",
        "pdm run test-profile -- src/adam_core",
        'ADAM_CORE_LIVE_HORIZONS: "1"',
        'ADAM_CORE_LIVE_QUERY_CLIENTS: "1"',
        "pdm run test-live-integrations --",
    ):
        assert extended_coverage.count(check) == 1


def _mutated_release_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    original: str,
    replacement: str,
) -> list[str]:
    workflow = (
        ROOT / ".github/workflows/release-candidate-wheel-matrix.yml"
    ).read_text()
    assert workflow.count(original) == 1
    path = tmp_path / "release-candidate-wheel-matrix.yml"
    path.write_text(workflow.replace(original, replacement, 1))
    monkeypatch.setattr(check_pdm_ci_scripts, "RELEASE_WORKFLOW", path)
    with (ROOT / "pyproject.toml").open("rb") as source:
        project = tomllib.load(source)
    return check_pdm_ci_scripts._release_workflow_failures(project)


def _mutated_rust_crate_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    original: str,
    replacement: str,
) -> list[str]:
    workflow = (ROOT / ".github/workflows/rust-crate-release-candidate.yml").read_text()
    assert workflow.count(original) == 1
    path = tmp_path / "rust-crate-release-candidate.yml"
    path.write_text(workflow.replace(original, replacement, 1))
    monkeypatch.setattr(check_pdm_ci_scripts, "RUST_CRATE_WORKFLOW", path)
    return check_pdm_ci_scripts._rust_msrv_dependency_failures()


def _mutated_stable_publication_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workflow_name: str,
    original: str,
    replacement: str,
) -> list[str]:
    source_dir = ROOT / ".github/workflows"
    workflow_dir = tmp_path / "workflows"
    shutil.copytree(source_dir, workflow_dir)
    path = workflow_dir / workflow_name
    text = path.read_text()
    assert text.count(original) == 1
    path.write_text(text.replace(original, replacement, 1))
    monkeypatch.setattr(check_pdm_ci_scripts, "WORKFLOW_DIR", workflow_dir)
    return check_pdm_ci_scripts._stable_publication_failures()


@pytest.mark.parametrize(
    ("workflow_name", "original", "replacement"),
    [
        ("publish.yml", "        default: 0.9.0", "        default: 0.9.1"),
        (
            "publish.yml",
            '          test "$GITHUB_REF" = "refs/tags/v$EXPECTED_VERSION"\n',
            "",
        ),
        (
            "publish.yml",
            '          test "$CONFIRMATION" = "publish adam-core $EXPECTED_VERSION from $EXPECTED_SHA to pypi"\n',
            "",
        ),
        (
            "publish.yml",
            '          test "$(jq -r .head_sha <<<"$RUN_JSON")" = "$EXPECTED_SHA"\n',
            "",
        ),
        (
            "publish.yml",
            '          test "$(jq -r .name <<<"$RUN_JSON")" = "Release candidate wheel matrix"\n',
            "",
        ),
        (
            "publish.yml",
            '            >> "$GITHUB_OUTPUT"\n',
            '            >> "$GITHUB_OUTPUT"\n          python migration/scripts/build_release_wheel.py\n',
        ),
        (
            "publish-crates.yml",
            "        default: 0.9.0",
            "        default: 0.9.1",
        ),
        (
            "publish-crates.yml",
            '          test "$CONFIRMATION" = "publish $EXPECTED_VERSION from $EXPECTED_SHA to crates.io"\n',
            "",
        ),
        (
            "publish-crates.yml",
            '          test "$(jq -r .name <<<"$RUN_JSON")" = "Rust crate release candidate"\n',
            "",
        ),
        (
            "publish-crates.yml",
            "    environment: crates-io",
            "    environment: crates-preview",
        ),
        (
            "publish-crates.yml",
            "rust-lang/crates-io-auth-action@c6f97d42243bad5fab37ca0427f495c86d5b1a18",
            "rust-lang/crates-io-auth-action@0000000000000000000000000000000000000000",
        ),
        ("publish-crates.yml", "            --execute\n", ""),
    ],
)
def test_stable_publication_policy_rejects_gate_mutations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workflow_name: str,
    original: str,
    replacement: str,
) -> None:
    failures = _mutated_stable_publication_failures(
        tmp_path, monkeypatch, workflow_name, original, replacement
    )

    assert failures


@pytest.mark.parametrize(
    ("workflow_name", "original", "replacement"),
    [
        (
            "publish.yml",
            "on:\n  workflow_dispatch:\n",
            "on:\n  release:\n    types: [published]\n  workflow_dispatch:\n",
        ),
        (
            "publish.yml",
            "on:\n  workflow_dispatch:\n",
            'on:\n  workflow_run:\n    workflows: ["Release candidate wheel matrix"]\n    types: [completed]\n  workflow_dispatch:\n',
        ),
        (
            "publish.yml",
            "on:\n  workflow_dispatch:\n",
            "on:\n  push: {tags: ['v*']}\n  workflow_dispatch:\n",
        ),
        (
            "publish.yml",
            "          packages-dir: upload-dist/\n",
            "          packages-dir: upload-dist/\n"
            "          password: ${{ secrets.PYPI_API_TOKEN }}\n",
        ),
        (
            "publish.yml",
            "permissions:\n  contents: read\n  actions: read\n",
            "permissions:\n  contents: read\n  actions: read\n  id-token: write\n",
        ),
        (
            "publish.yml",
            "          if expected_version.is_prerelease or expected_version.is_devrelease:\n"
            '              raise SystemExit(f"only stable versions may be published: {expected_version}")\n',
            "",
        ),
        (
            "publish.yml",
            "            push|workflow_dispatch) ;;\n",
            "            *) ;;\n",
        ),
        (
            "publish.yml",
            '          test "$(jq -r .conclusion <<<"$RUN_JSON")" = success\n',
            "",
        ),
        (
            "publish-crates.yml",
            "on:\n  workflow_dispatch:\n",
            "on:\n  release:\n    types: [published]\n  workflow_dispatch:\n",
        ),
        (
            "publish-crates.yml",
            "          - trusted-publishing\n",
            "          - trusted-publishing\n          - static-token\n",
        ),
        (
            "publish-crates.yml",
            'env:\n  PYTHON_SOURCE_VERSION: "0.9.0"\n',
            'env:\n  PYTHON_SOURCE_VERSION: "0.9.0"\n'
            "  CARGO_REGISTRY_TOKEN: ${{ secrets.CARGO_REGISTRY_TOKEN }}\n",
        ),
        (
            "publish-crates.yml",
            "          (cd accepted-crates && sha256sum -c SHA256SUMS)\n",
            "",
        ),
        (
            "publish-crates.yml",
            "            push|workflow_dispatch) ;;\n",
            "            *) ;;\n",
        ),
        (
            "publish-crates.yml",
            '          test "$(jq -r .conclusion <<<"$RUN_JSON")" = success\n',
            "",
        ),
        (
            "publish-crates.yml",
            "          test \"$(find accepted-crates -maxdepth 1 -name '*.crate' | wc -l | tr -d ' ')\" = 6\n",
            "",
        ),
    ],
)
def test_reviewed_stable_publisher_mutations_fail_preflight(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workflow_name: str,
    original: str,
    replacement: str,
) -> None:
    failures = _mutated_stable_publication_failures(
        tmp_path, monkeypatch, workflow_name, original, replacement
    )

    assert failures


@pytest.mark.parametrize(
    ("case", "workflow_name", "original", "replacement"),
    [
        (
            "continue-on-error",
            "publish-crates.yml",
            "      - name: Verify candidate run provenance and success\n",
            "      - name: Verify candidate run provenance and success\n"
            "        continue-on-error: true\n",
        ),
        (
            "if-always",
            "publish-crates.yml",
            "      - name: Upload exact reviewed archives in dependency order\n",
            "      - name: Upload exact reviewed archives in dependency order\n"
            "        if: always()\n",
        ),
        (
            "reordered-guards",
            "publish-crates.yml",
            "      - name: Verify exact stable tag and irreversible-action confirmation\n"
            "        env:\n"
            "          CONFIRMATION: ${{ inputs.confirmation }}\n"
            "          EXPECTED_VERSION: ${{ inputs.expected_version }}\n"
            "          EXPECTED_SHA: ${{ github.sha }}\n"
            "        run: |\n"
            "          set -euo pipefail\n"
            '          test "$GITHUB_REF" = "refs/tags/v$EXPECTED_VERSION"\n'
            '          test "$CONFIRMATION" = "publish $EXPECTED_VERSION from $EXPECTED_SHA to crates.io"\n'
            "      - name: Verify source stable versions and exact internal pins\n"
            "        run: |\n"
            "          python migration/scripts/verify_preview_versions.py \\\n"
            '            --python-version "$PYTHON_SOURCE_VERSION" \\\n'
            '            --rust-version "${{ inputs.expected_version }}" \\\n'
            "            --channel stable\n",
            "      - name: Verify source stable versions and exact internal pins\n"
            "        run: |\n"
            "          python migration/scripts/verify_preview_versions.py \\\n"
            '            --python-version "$PYTHON_SOURCE_VERSION" \\\n'
            '            --rust-version "${{ inputs.expected_version }}" \\\n'
            "            --channel stable\n"
            "      - name: Verify exact stable tag and irreversible-action confirmation\n"
            "        env:\n"
            "          CONFIRMATION: ${{ inputs.confirmation }}\n"
            "          EXPECTED_VERSION: ${{ inputs.expected_version }}\n"
            "          EXPECTED_SHA: ${{ github.sha }}\n"
            "        run: |\n"
            "          set -euo pipefail\n"
            '          test "$GITHUB_REF" = "refs/tags/v$EXPECTED_VERSION"\n'
            '          test "$CONFIRMATION" = "publish $EXPECTED_VERSION from $EXPECTED_SHA to crates.io"\n',
        ),
        (
            "shell-or-true",
            "publish-crates.yml",
            "          (cd accepted-crates && sha256sum -c SHA256SUMS)\n",
            "          (cd accepted-crates && sha256sum -c SHA256SUMS) || true\n",
        ),
        (
            "folded-run",
            "publish-crates.yml",
            "        run: |\n"
            "          set -euo pipefail\n"
            '          test "$GITHUB_REF"',
            "        run: >\n"
            "          set -euo pipefail\n"
            '          test "$GITHUB_REF"',
        ),
        (
            "extra-action",
            "publish-crates.yml",
            "      - name: Acquire crates.io trusted-publishing token\n",
            "      - uses: attacker/exfiltrate-oidc@main\n"
            "      - name: Acquire crates.io trusted-publishing token\n",
        ),
        (
            "cargo-publish",
            "publish-crates.yml",
            "            --execute\n",
            "            --execute\n          cargo publish --workspace\n",
        ),
        (
            "test-pypi-destination",
            "publish.yml",
            "          packages-dir: upload-dist/\n",
            "          packages-dir: upload-dist/\n"
            "          repository-url: https://test.pypi.org/legacy/\n",
        ),
        (
            "vars-token",
            "publish-crates.yml",
            "          CARGO_REGISTRY_TOKEN: ${{ steps.auth.outputs.token }}\n",
            "          CARGO_REGISTRY_TOKEN: ${{ steps.auth.outputs.token }}\n"
            "          CARGO_REGISTRIES_CRATES_IO_TOKEN: ${{ vars.CRATES_IO_TOKEN }}\n",
        ),
        (
            "candidate-escaped-keys",
            "rust-crate-release-candidate.yml",
            "  package-and-test:\n",
            "  package-and-test:\n"
            '    "environm\\x65nt": crates-io\n'
            '    "permi\\x73sions":\n'
            '      "id-tok\\x65n": write\n',
        ),
        (
            "candidate-explicit-key",
            "release-candidate-wheel-matrix.yml",
            "  artifact-acceptance:\n",
            "  artifact-acceptance:\n    ? permissions\n    : write-all\n",
        ),
        (
            "candidate-tagged-key",
            "rust-crate-release-candidate.yml",
            "  package-and-test:\n",
            "  package-and-test:\n    !!str permissions: write-all\n",
        ),
        (
            "tier1-commented-identity",
            "tier1-dependent-smoke.yml",
            '          assert version("adam-core") == adam_core.__version__ == "0.9.0"\n'
            '          assert version("adam-assist") == assist_version\n'
            "          PY\n"
            "      - name: Run dependent import smoke\n",
            '          # assert version("adam-core") == adam_core.__version__ == "0.9.0"\n'
            '          assert version("adam-assist") == assist_version\n'
            "          PY\n"
            "      - name: Run dependent import smoke\n",
        ),
    ],
)
def test_protected_full_file_pins_reject_r1_r2_r3_mutations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    workflow_name: str,
    original: str,
    replacement: str,
) -> None:
    failures = _mutated_stable_publication_failures(
        tmp_path, monkeypatch, workflow_name, original, replacement
    )

    diagnostic = "\n".join(failures)
    assert f".github/workflows/{workflow_name}" in diagnostic, case
    assert "protected workflow SHA-256 mismatch" in diagnostic, case
    assert "expected" in diagnostic and "actual" in diagnostic, case


def _copy_workflows_and_patch_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    workflow_dir = tmp_path / "workflows"
    shutil.copytree(ROOT / ".github/workflows", workflow_dir)
    monkeypatch.setattr(check_pdm_ci_scripts, "WORKFLOW_DIR", workflow_dir)
    return workflow_dir


def test_protected_workflow_pins_match_reviewed_raw_bytes() -> None:
    workflow_dir = ROOT / ".github/workflows"
    actual = {
        name: hashlib.sha256((workflow_dir / name).read_bytes()).hexdigest()
        for name in check_pdm_ci_scripts.PROTECTED_WORKFLOW_SHA256
    }

    assert actual == check_pdm_ci_scripts.PROTECTED_WORKFLOW_SHA256
    assert check_pdm_ci_scripts._protected_workflow_hash_failures() == []


def test_protected_workflow_pin_missing_file_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workflow_dir = _copy_workflows_and_patch_dir(tmp_path, monkeypatch)
    (workflow_dir / "publish.yml").unlink()

    failures = check_pdm_ci_scripts._protected_workflow_hash_failures()

    assert any(
        failure.startswith("protected workflow missing: .github/workflows/publish.yml")
        for failure in failures
    )


def test_protected_workflow_pin_extra_file_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workflow_dir = _copy_workflows_and_patch_dir(tmp_path, monkeypatch)
    (workflow_dir / "publish-shadow.yml").write_bytes(b"name: shadow\n")

    failures = check_pdm_ci_scripts._protected_workflow_hash_failures()

    assert failures == [
        "unexpected protected workflow file: "
        ".github/workflows/publish-shadow.yml; add it to the closed reviewed "
        "inventory only after explicit review, or remove it"
    ]


def test_protected_workflow_pin_hashes_raw_bytes_without_normalization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workflow_dir = _copy_workflows_and_patch_dir(tmp_path, monkeypatch)
    path = workflow_dir / "publish-crates.yml"
    path.write_bytes(path.read_bytes() + b" ")

    failures = check_pdm_ci_scripts._protected_workflow_hash_failures()

    diagnostic = "\n".join(failures)
    assert "protected workflow SHA-256 mismatch" in diagnostic
    assert ".github/workflows/publish-crates.yml" in diagnostic
    assert (
        check_pdm_ci_scripts.PROTECTED_WORKFLOW_SHA256["publish-crates.yml"]
        in diagnostic
    )
    assert hashlib.sha256(path.read_bytes()).hexdigest() in diagnostic


def test_protected_workflow_pin_update_instructions_and_trust_model() -> None:
    instructions = check_pdm_ci_scripts.PROTECTED_WORKFLOW_PIN_UPDATE_INSTRUCTIONS
    trust_model = check_pdm_ci_scripts.PROTECTED_WORKFLOW_PIN_TRUST_MODEL

    assert "workflow and its SHA-256 pin together" in instructions
    assert "same explicit review" in instructions
    assert "rerun all protected-workflow mutation controls" in instructions
    assert "review tripwire" in trust_model
    assert "not an independent trust boundary" in trust_model


def test_stable_publishers_are_v080_bytes_with_exact_version_substitutions() -> None:
    workflow_dir = ROOT / ".github/workflows"
    v080_sha256 = {
        "publish.yml": "5a8930fedd2e6207adf161ddc213d4cab216b41b14d172762c2c3c91a9920eb9",
        "publish-crates.yml": "c754da2b69bf57b1e1e364949c57a2f7b744b03a71f08c61862a919eb610acc2",
    }

    for name, expected in v080_sha256.items():
        reviewed = (workflow_dir / name).read_bytes()
        assert reviewed.count(b"0.9.0") == 2
        restored_v080 = reviewed.replace(b"0.9.0", b"0.8.0")
        assert hashlib.sha256(restored_v080).hexdigest() == expected


def test_reviewed_tier1_identity_mutation_fails_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workflow = (ROOT / ".github/workflows/tier1-dependent-smoke.yml").read_text()
    original = 'assert version("adam-core") == adam_core.__version__ == "0.9.0"'
    replacement = 'assert version("adam-core") == adam_core.__version__ == "0.9.0rc1"'
    assert workflow.count(original) == 2
    path = tmp_path / "tier1-dependent-smoke.yml"
    path.write_text(workflow.replace(original, replacement, 1))
    monkeypatch.setattr(check_pdm_ci_scripts, "TIER1_WORKFLOW", path)

    failures = check_pdm_ci_scripts._tier1_exact_ref_failures()

    assert failures


@pytest.mark.parametrize(
    ("original", "replacement"),
    [
        (
            "on:\n  workflow_dispatch:\n",
            'on:\n  push:\n    branches: ["candidate/**"]\n  workflow_dispatch:\n',
        ),
        (
            "on:\n  workflow_dispatch:\n",
            "on:\n  pull_request:\n  workflow_dispatch:\n",
        ),
        (
            "on:\n  workflow_dispatch:\n",
            'on:\n  schedule:\n    - cron: "0 3 * * *"\n  workflow_dispatch:\n',
        ),
        (
            "on:\n  workflow_dispatch:\n",
            "on:\n  push:\n",
        ),
        (
            "permissions:\n  contents: read\n",
            "permissions:\n  contents: write\n",
        ),
        (
            "permissions:\n  contents: read\n",
            "permissions:\n  contents: read\n  id-token: write\n",
        ),
        (
            '  ADAM_CORE_RELEASE_BUILD: "1"\n',
            '  ADAM_CORE_RELEASE_BUILD: "1"\n'
            "  TWINE_PASSWORD: ${{ secrets.PYPI_API_TOKEN }}\n",
        ),
        (
            "  artifact-acceptance:\n",
            "  artifact-acceptance:\n" "    permissions:\n" "      contents: write\n",
        ),
        (
            "  artifact-acceptance:\n",
            "  artifact-acceptance:\n" "    environment: release\n",
        ),
    ],
)
def test_release_policy_rejects_trigger_permission_or_secret_escalation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    original: str,
    replacement: str,
) -> None:
    failures = _mutated_release_failures(tmp_path, monkeypatch, original, replacement)

    assert failures
    assert any(
        "exact audited dispatch-only/read-only block" in failure
        or "must have exactly one top-level permissions block" in failure
        or "must not request" in failure
        for failure in failures
    )


@pytest.mark.parametrize(
    ("original", "replacement"),
    [
        (
            'branches: ["rust-migration-*", "release/adam-core-*"]',
            'branches: ["rust-migration-*", "release/adam-core-*", "candidate/**"]',
        ),
        (
            "  package-and-test:\n",
            "  package-and-test:\n" "    permissions:\n" "      id-token: write\n",
        ),
        (
            "  package-and-test:\n",
            "  package-and-test:\n"
            "    env:\n"
            "      CARGO_REGISTRY_TOKEN: ${{ secrets.CARGO_REGISTRY_TOKEN }}\n",
        ),
    ],
)
def test_crate_policy_rejects_trigger_permission_or_secret_escalation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    original: str,
    replacement: str,
) -> None:
    failures = _mutated_rust_crate_failures(
        tmp_path, monkeypatch, original, replacement
    )

    assert failures
    assert any(
        "exact audited trigger/branch/read-only block" in failure
        or "must have exactly one top-level permissions block" in failure
        or "must not request" in failure
        for failure in failures
    )


@pytest.mark.parametrize(
    ("snippet", "expected"),
    [
        ('"permissions": write-all', "permissions block"),
        ("'environment': pypi", "GitHub environment"),
        ('"id-token": write', "OIDC permission"),
        ("ALL: ${{ toJSON(secrets) }}", "Actions secrets context"),
        ("secrets: inherit", "Actions secrets context"),
        ("T: ${{ format('{0}', secrets) }}", "Actions secrets context"),
        ("GH_TOKEN: ${{ github['token'] }}", "GitHub token"),
        ('GH_TOKEN: ${{ github["token"] }}', "GitHub token"),
    ],
)
def test_nonpublishing_policy_rejects_quoted_keys_and_whole_context_secrets(
    snippet: str, expected: str
) -> None:
    text = "permissions:\n  contents: read\n" + snippet + "\n"

    failures = check_pdm_ci_scripts._nonpublishing_workflow_security_failures(
        "test workflow", text
    )

    assert any(expected in failure for failure in failures)


@pytest.mark.parametrize(
    ("step_name", "condition"),
    [
        ("Run Core wheel acceptance", "${{ matrix.python-version != '3.14' }}"),
        (
            "Run Core wheel acceptance",
            "${{ always() && matrix.python-version != '3.14' }}",
        ),
        (
            "Inspect adam-core wheel contents",
            "${{ matrix['python-version'] == '3.14' }}",
        ),
    ],
)
def test_release_policy_rejects_python_version_step_conditions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    step_name: str,
    condition: str,
) -> None:
    original = f"      - name: {step_name}\n        shell: bash\n"
    replacement = (
        f"      - name: {step_name}\n"
        f"        if: {condition}\n"
        "        shell: bash\n"
    )

    failures = _mutated_release_failures(tmp_path, monkeypatch, original, replacement)

    assert any("must not use matrix.python-version" in failure for failure in failures)
    if step_name == "Run Core wheel acceptance":
        assert any(
            "Core wheel acceptance step must be unconditional" in failure
            for failure in failures
        )
    else:
        assert any(
            "wheel-content inspection step must be unconditional" in failure
            for failure in failures
        )


@pytest.mark.parametrize(
    ("original", "replacement", "message"),
    [
        (
            "  workflow_dispatch:\n",
            "  workflow_dispatch:\n"
            "    inputs:\n"
            "      adam_assist_ref:\n"
            "        required: true\n",
            "must not own downstream Assist work",
        ),
        (
            '        python-version: ["3.11", "3.12", "3.13", "3.14"]\n',
            '        python-version: ["3.11", "3.12", "3.13"]\n',
            "must contain exactly CPython",
        ),
        (
            "        platform:\n",
            "        exclude:\n"
            '          - python-version: "3.14"\n'
            "        platform:\n",
            "only python-version and platform axes",
        ),
        (
            "        platform:\n",
            "        include:\n"
            '          - python-version: "3.14"\n'
            "        platform:\n",
            "only python-version and platform axes",
        ),
        (
            "          - name: macos-x86_64\n"
            "            runner: macos-15-intel\n"
            "            system: Darwin-x86_64\n"
            "            family: native\n"
            "            wheel_tag: macosx*x86_64\n"
            "    steps:\n",
            "          - name: macos-x86_64\n"
            "            runner: macos-15-intel\n"
            "            system: Darwin-x86_64\n"
            "            family: native\n"
            "            wheel_tag: macosx*x86_64\n"
            "          - name: manylinux-ppc64le\n"
            "            runner: ubuntu-latest\n"
            "            system: Linux-ppc64le\n"
            "            family: manylinux\n"
            "            target: powerpc64le-unknown-linux-gnu\n"
            "            wheel_tag: manylinux*ppc64le\n"
            "    steps:\n",
            "exactly four supported platforms",
        ),
    ],
)
def test_release_policy_rejects_nonuniform_matrix_or_downstream_input(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    original: str,
    replacement: str,
    message: str,
) -> None:
    failures = _mutated_release_failures(tmp_path, monkeypatch, original, replacement)

    assert any(message in failure for failure in failures)


@pytest.mark.parametrize(
    ("original", "replacement", "message"),
    [
        (
            "      - name: Run Core wheel acceptance\n",
            "      - name: Run version-specific wheel acceptance\n",
            "exactly one unconditional Core wheel acceptance step",
        ),
        (
            "          python migration/scripts/run_core_wheel_acceptance.py\n",
            "          python migration/scripts/run_clean_room_artifact_acceptance.py\n",
            "run_core_wheel_acceptance.py",
        ),
        (
            '          --wheelhouse "$GITHUB_WORKSPACE/wheelhouse"\n',
            '          --wheelhouse "$RUNNER_TEMP/wheelhouse"\n',
            "--wheelhouse",
        ),
        (
            '          --expected-commit "$GITHUB_SHA"\n',
            '          --expected-commit "HEAD"\n',
            "--expected-commit",
        ),
        (
            '          --expected-wheel-tag "${{ matrix.platform.wheel_tag }}"\n',
            '          --ignored-wheel-tag "${{ matrix.platform.wheel_tag }}"\n',
            "--expected-wheel-tag",
        ),
        (
            "      - name: Checkout adam-core candidate\n"
            "        uses: actions/checkout@v4\n"
            "        with:\n"
            "          fetch-depth: 0\n",
            "      - name: Embedded Python test\n"
            "        run: |\n"
            "          python - <<'PY'\n"
            "          print('forbidden')\n"
            "          PY\n"
            "      - name: Checkout adam-core candidate\n"
            "        uses: actions/checkout@v4\n"
            "        with:\n"
            "          fetch-depth: 0\n",
            "must not embed shell heredocs or inline Python programs",
        ),
    ],
)
def test_release_policy_rejects_weakened_core_acceptance_checks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    original: str,
    replacement: str,
    message: str,
) -> None:
    failures = _mutated_release_failures(tmp_path, monkeypatch, original, replacement)

    assert any(message in failure for failure in failures)


@pytest.mark.parametrize(
    "embedded_run",
    [
        "          cat <<'EOF'\n          forbidden\n          EOF\n",
        "          python -c \"print('forbidden')\"\n",
    ],
)
def test_release_policy_rejects_other_heredoc_or_inline_python(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    embedded_run: str,
) -> None:
    original = (
        "      - name: Checkout adam-core candidate\n"
        "        uses: actions/checkout@v4\n"
        "        with:\n"
        "          fetch-depth: 0\n"
    )
    replacement = (
        "      - name: Embedded program\n"
        "        run: |\n"
        f"{embedded_run}"
        f"{original}"
    )

    failures = _mutated_release_failures(tmp_path, monkeypatch, original, replacement)

    assert any(
        "must not embed shell heredocs or inline Python programs" in failure
        for failure in failures
    )


@pytest.mark.parametrize(
    ("original", "replacement"),
    [
        ('  ADAM_CORE_RELEASE_BUILD: "1"', '  ADAM_CORE_RELEASE_BUILD: "0"'),
        (
            "  ADAM_CORE_BUILD_COMMIT: ${{ github.sha }}",
            "  ADAM_CORE_BUILD_COMMIT: HEAD",
        ),
        (
            "env -u ADAM_CORE_RELEASE_BUILD -u ADAM_CORE_BUILD_COMMIT",
            "env -u ADAM_CORE_BUILD_COMMIT",
        ),
        (
            "env -u ADAM_CORE_RELEASE_BUILD -u ADAM_CORE_BUILD_COMMIT",
            "env -u ADAM_CORE_RELEASE_BUILD",
        ),
        (
            "env -u ADAM_CORE_RELEASE_BUILD -u ADAM_CORE_BUILD_COMMIT",
            "env",
        ),
    ],
)
def test_release_policy_rejects_artifact_or_extended_install_env_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    original: str,
    replacement: str,
) -> None:
    workflow = (
        ROOT / ".github/workflows/release-candidate-wheel-matrix.yml"
    ).read_text()
    assert original in workflow
    mutated = workflow.replace(original, replacement, 1)
    path = tmp_path / "release-candidate-wheel-matrix.yml"
    path.write_text(mutated)
    monkeypatch.setattr(check_pdm_ci_scripts, "RELEASE_WORKFLOW", path)
    with (ROOT / "pyproject.toml").open("rb") as source:
        project = tomllib.load(source)

    failures = check_pdm_ci_scripts._release_workflow_failures(project)

    assert any(
        "artifact-build environment" in failure
        or "remove both release-identity variables" in failure
        for failure in failures
    )


@pytest.mark.parametrize(
    ("original", "replacement"),
    [
        ("    continue-on-error: true", "    continue-on-error: false"),
        (
            "  artifact-acceptance:\n",
            "  artifact-acceptance:\n    continue-on-error: true\n",
        ),
        ("    needs: artifact-acceptance", "    needs: lint"),
        (
            "    if: ${{ inputs.run_extended_coverage }}",
            "    if: ${{ always() }}",
        ),
        (
            "    if: ${{ inputs.run_extended_coverage }}",
            "    if: ${{ inputs.run_extended_coverage }} || true",
        ),
        ("        default: false", "        default: true"),
        (
            "cargo test -p adam_core_rs_kernel_data -- --ignored",
            "cargo test -p adam_core_rs_kernel_data",
        ),
        (
            "pdm run test-profile -- src/adam_core",
            "pdm run test-profile",
        ),
        ('ADAM_CORE_LIVE_HORIZONS: "1"', 'ADAM_CORE_LIVE_HORIZONS: "0"'),
        (
            'ADAM_CORE_LIVE_QUERY_CLIENTS: "1"',
            'ADAM_CORE_LIVE_QUERY_CLIENTS: "0"',
        ),
        ("pdm run test-live-integrations --", "pdm run test --"),
    ],
)
def test_release_policy_rejects_extended_coverage_boundary_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    original: str,
    replacement: str,
) -> None:
    workflow = (
        ROOT / ".github/workflows/release-candidate-wheel-matrix.yml"
    ).read_text()
    assert original in workflow
    path = tmp_path / "release-candidate-wheel-matrix.yml"
    path.write_text(workflow.replace(original, replacement, 1))
    monkeypatch.setattr(check_pdm_ci_scripts, "RELEASE_WORKFLOW", path)
    with (ROOT / "pyproject.toml").open("rb") as source:
        project = tomllib.load(source)

    failures = check_pdm_ci_scripts._release_workflow_failures(project)

    assert any(
        "hard gating" in failure
        or "non-gating" in failure
        or "depend on artifact acceptance" in failure
        or "dispatch input" in failure
        or "dispatch condition" in failure
        or "exact reviewed block" in failure
        or "retain slow/live check" in failure
        for failure in failures
    )


@pytest.mark.parametrize(
    ("original", "replacement"),
    [
        (
            'python migration/scripts/verify_ziglang_build_tool.py "$ziglang_wheelhouse"',
            'echo "$ziglang_wheelhouse"',
        ),
        (
            'python migration/scripts/verify_ziglang_build_tool.py "$ziglang_wheelhouse"',
            'python migration/scripts/verify_ziglang_build_tool.py "$ziglang_wheelhouse" || true',
        ),
        (
            "python -m pip install --isolated --no-deps --no-index",
            "python -m pip install --isolated --no-deps",
        ),
        ('"ziglang==0.17.0"', '"ziglang==0.17.1"'),
    ],
)
def test_release_policy_rejects_zig_builder_provenance_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    original: str,
    replacement: str,
) -> None:
    failures = _mutated_release_failures(tmp_path, monkeypatch, original, replacement)
    assert any(
        "exact build tool" in failure
        or "exact Zig verifier" in failure
        or "verified Zig wheel offline" in failure
        for failure in failures
    )


@pytest.mark.parametrize(
    ("original", "replacement"),
    [
        (
            "    if: ${{ inputs.run_extended_coverage }}\n",
            "    if: ${{ inputs.run_extended_coverage }}\n      || true\n",
        ),
        (
            "    name: Slow fixtures and live service integrations\n"
            "    if: ${{ inputs.run_extended_coverage }}\n",
            '    name: "Slow fixtures and live service integrations\n'
            "    if: ${{ inputs.run_extended_coverage }}\n"
            '    "\n',
        ),
        (
            "    if: ${{ inputs.run_extended_coverage }}",
            "    if: ${{ inputs.run_extended_coverage }}  # gate",
        ),
    ],
)
def test_release_policy_rejects_nonliteral_extended_header(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    original: str,
    replacement: str,
) -> None:
    failures = _mutated_release_failures(tmp_path, monkeypatch, original, replacement)

    assert "extended coverage header must equal the exact reviewed block" in failures


@pytest.mark.parametrize(
    "extra_job",
    [
        "\n  live-alt:\n    runs-on: ubuntu-latest\n    steps:\n"
        "      - run: echo inert\n",
        '\n  "live-alt":\n    runs-on: ubuntu-latest\n    steps:\n'
        "      - run: echo inert\n",
        "\n  live-alt: {runs-on: ubuntu-latest, steps: [{run: echo inert}]}\n",
        '\n  "live-alt": {runs-on: ubuntu-latest, steps: [{run: echo inert}]}\n',
        "\n  live-alt: &inert\n    runs-on: ubuntu-latest\n    steps:\n"
        "      - run: echo inert\n",
        "\n  ? live-alt\n  : {runs-on: ubuntu-latest, " "steps: [{run: echo inert}]}\n",
        "\n  live-alt: !!map\n    runs-on: ubuntu-latest\n    steps:\n"
        "      - run: echo inert\n",
    ],
)
def test_release_policy_rejects_unexpected_top_level_job_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra_job: str
) -> None:
    final_run_line = (
        "            src/adam_core/orbits/query/tests/test_query_clients_live.py\n"
    )
    failures = _mutated_release_failures(
        tmp_path,
        monkeypatch,
        final_run_line,
        final_run_line + extra_job,
    )

    assert any("workflow jobs must be exactly" in failure for failure in failures)


@pytest.mark.parametrize(
    ("original", "replacement"),
    [
        (
            "          python migration/scripts/verify_ziglang_build_tool.py "
            '"$ziglang_wheelhouse"',
            "          set +e\n"
            "          python migration/scripts/verify_ziglang_build_tool.py "
            '"$ziglang_wheelhouse"',
        ),
        (
            "          python migration/scripts/verify_ziglang_build_tool.py "
            '"$ziglang_wheelhouse"',
            "          if false; then\n"
            "          python migration/scripts/verify_ziglang_build_tool.py "
            '"$ziglang_wheelhouse"\n'
            "          fi",
        ),
        (
            "          python migration/scripts/verify_ziglang_build_tool.py "
            '"$ziglang_wheelhouse"',
            "          (\n"
            "          python migration/scripts/verify_ziglang_build_tool.py "
            '"$ziglang_wheelhouse"\n'
            "          ) || true",
        ),
        (
            "          python -m pip download --isolated --no-deps "
            '--only-binary=:all: --dest "$ziglang_wheelhouse" '
            '"ziglang==0.17.0"',
            "          python -m pip download --isolated --no-deps "
            '--only-binary=:all: --dest "$ziglang_wheelhouse" '
            '"ziglang==0.17.0" ||',
        ),
        (
            "          python -m pip install --isolated --no-deps --no-index \\\n"
            '            "${ziglang_wheels[0]}"',
            "          python -m pip install --isolated --no-deps --no-index \\\n"
            '            "${ziglang_wheels[0]}"\n'
            "          python -m pip install --force-reinstall --no-deps "
            '"ziglang==0.17.0.post0"',
        ),
        (
            '          ziglang_wheels=("$ziglang_wheelhouse"/ziglang-*.whl)',
            '          ziglang_wheels=("$RUNNER_TEMP"/other/ziglang-*.whl)',
        ),
        (
            "          python -m pip download --isolated --no-deps "
            '--only-binary=:all: --dest "$ziglang_wheelhouse" '
            '"ziglang==0.17.0"\n'
            "          python migration/scripts/verify_ziglang_build_tool.py "
            '"$ziglang_wheelhouse"',
            "          python migration/scripts/verify_ziglang_build_tool.py "
            '"$ziglang_wheelhouse"\n'
            "          python -m pip download --isolated --no-deps "
            '--only-binary=:all: --dest "$ziglang_wheelhouse" '
            '"ziglang==0.17.0"',
        ),
    ],
)
def test_release_policy_rejects_nonliteral_zig_install_step(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    original: str,
    replacement: str,
) -> None:
    failures = _mutated_release_failures(tmp_path, monkeypatch, original, replacement)

    assert "Zig install step must equal the exact reviewed block" in failures


def test_release_policy_requires_zig_verification_before_offline_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workflow = (
        ROOT / ".github/workflows/release-candidate-wheel-matrix.yml"
    ).read_text()
    verifier = (
        "          python migration/scripts/verify_ziglang_build_tool.py "
        '"$ziglang_wheelhouse"\n'
    )
    install = (
        "          python -m pip install --isolated --no-deps --no-index \\\n"
        '            "${ziglang_wheels[0]}"\n'
    )
    assert workflow.count(verifier) == 1
    assert workflow.count(install) == 1
    mutated = workflow.replace(verifier, "", 1).replace(install, install + verifier, 1)
    path = tmp_path / "release-candidate-wheel-matrix.yml"
    path.write_text(mutated)
    monkeypatch.setattr(check_pdm_ci_scripts, "RELEASE_WORKFLOW", path)
    with (ROOT / "pyproject.toml").open("rb") as source:
        project = tomllib.load(source)

    failures = check_pdm_ci_scripts._release_workflow_failures(project)

    assert any("verifier before" in failure for failure in failures)


def test_release_builder_uses_declared_exact_tools_and_supported_targets() -> None:
    """The release matrix and fresh-build guard share one exact tool set."""

    with (ROOT / "pyproject.toml").open("rb") as source:
        project = tomllib.load(source)
    expected_tools = [
        "maturin==1.15.0",
        "packaging==25.0",
        "ziglang==0.17.0",
    ]
    assert project["dependency-groups"]["build"] == expected_tools
    assert "override-dependencies" not in project["tool"]["uv"]
    assert project["tool"]["uv"]["sources"]["adam-core"] == {"workspace": True}
    assert project["tool"]["pdm"]["scripts"]["release-build-environment-check"] == (
        "python migration/scripts/validate_release_build_environment.py"
    )

    with (ROOT / "uv.lock").open("rb") as source:
        lock = tomllib.load(source)
    packages = {package["name"]: package for package in lock["package"]}
    assert packages["adam-core"]["source"] == {"editable": "."}
    for name, version in (
        ("maturin", "1.15.0"),
        ("packaging", "25.0"),
        ("ziglang", "0.17.0"),
    ):
        package = packages[name]
        assert package["version"] == version
        assert package["source"] == {"registry": "https://pypi.org/simple"}
        artifacts = ([package["sdist"]] if "sdist" in package else []) + package[
            "wheels"
        ]
        assert artifacts
        assert all(artifact["hash"].startswith("sha256:") for artifact in artifacts)
    assert any(
        dependency["name"] == "adam-core"
        for dependency in packages["mpcq"]["dependencies"]
    )

    workflow = (
        ROOT / ".github/workflows/release-candidate-wheel-matrix.yml"
    ).read_text()
    install_step = workflow.index("Install audited adam-core wheel builder")
    builder = workflow.index("python migration/scripts/build_release_wheel.py")
    inspector = workflow.index("python migration/scripts/check_wheel_artifacts.py")
    assert install_step < builder < inspector
    for tool in expected_tools:
        assert workflow.count(f'"{tool}"') == 1
        assert install_step < workflow.index(f'"{tool}"') < builder
    normalized_install = " ".join(workflow[install_step:builder].split())
    assert (
        "python -m pip download --isolated --no-deps --only-binary=:all: "
        '--dest "$ziglang_wheelhouse" "ziglang==0.17.0"' in normalized_install
    )
    assert (
        "python migration/scripts/verify_ziglang_build_tool.py "
        '"$ziglang_wheelhouse"' in normalized_install
    )
    assert "python -m pip install --isolated --no-deps --no-index" in normalized_install
    assert "--only-binary=:all: packaging" not in workflow
    expected_cells = {
        "manylinux-x86_64": (
            "runner: ubuntu-latest",
            "system: Linux-x86_64",
            "target: x86_64-unknown-linux-gnu",
            "wheel_tag: manylinux*x86_64",
        ),
        "manylinux-aarch64": (
            "runner: ubuntu-24.04-arm",
            "system: Linux-aarch64",
            "target: aarch64-unknown-linux-gnu",
            "wheel_tag: manylinux*aarch64",
        ),
    }
    for name, entries in expected_cells.items():
        actual = check_pdm_ci_scripts._release_matrix_cell(workflow, name)
        assert actual is not None
        assert all(entry in actual for entry in entries)
    assert check_pdm_ci_scripts._release_matrix_cell(workflow, "macos-arm64") == (
        "runner: macos-15",
        "system: Darwin-arm64",
        "family: native",
        "wheel_tag: macosx*arm64",
    )
    assert check_pdm_ci_scripts._release_matrix_cell(workflow, "macos-x86_64") == (
        "runner: macos-15-intel",
        "system: Darwin-x86_64",
        "family: native",
        "wheel_tag: macosx*x86_64",
    )
    assert "target: x86_64\n" not in workflow
    assert "target: aarch64\n" not in workflow

    pip_ci = (ROOT / ".github/workflows/pip-build-lint-test-coverage.yml").read_text()
    rust_job = pip_ci.split("  rust-smoke:", 1)[1].split("\n  benchmark:", 1)[0]
    assert "pdm install -G test -G build" in rust_job
    assert "pdm run release-build-environment-check --out dist" in rust_job
    assert "pdm run rust-build" not in rust_job
    assert (
        rust_job.index("pdm install -G test -G build")
        < rust_job.index("pdm run release-build-environment-check --out dist")
        < rust_job.index("pdm run wheel-inspect")
    )

    tier1 = (ROOT / ".github/workflows/tier1-dependent-smoke.yml").read_text()
    assert "pdm install -G test -G build" in tier1
    assert (
        tier1.index("pdm install -G test -G build")
        < tier1.index("pdm run rust-build")
        < tier1.index("pdm run wheel-inspect")
    )

    publish = (ROOT / ".github/workflows/publish.yml").read_text()
    exact_parser = 'python -m pip install --only-binary=:all: "packaging==25.0"'
    assert publish.count(exact_parser) == 1
    assert publish.index(exact_parser) < publish.index(
        "python migration/scripts/check_wheel_artifacts.py"
    )
    assert 'expected_python = {"cp311", "cp312", "cp313", "cp314"}' in publish
    assert publish.count("--expected-count 16") == 2
    assert (
        "test \"$(find dist -maxdepth 1 -name 'adam_core-*.whl' | "
        "wc -l | tr -d ' ')\" = 16" in publish
    )

    installation = (ROOT / "docs/source/getting_started/installation.rst").read_text()
    assert "pdm install -G test -G docs -G build" in installation


def test_kernel_data_constrains_icu_for_clean_rust_1_87_consumers() -> None:
    manifest_path = ROOT / "rust/adam_core_rs_kernel_data/Cargo.toml"
    with manifest_path.open("rb") as source:
        dependencies = tomllib.load(source)["dependencies"]

    expected = {"version": "=2.2.0", "default-features": False}
    for name in (
        "icu_locale_core",
        "icu_normalizer",
        "icu_properties",
        "icu_provider",
    ):
        assert dependencies[name] == expected
    assert dependencies["rawzip"] == "=0.5.2"
    assert "zip" not in dependencies
    assert dependencies["flate2"] == {
        "version": "1",
        "default-features": False,
        "features": ["rust_backend"],
    }

    with (ROOT / "rust/adam_core_rs_coords/Cargo.toml").open("rb") as source:
        coords_dependencies = tomllib.load(source)["dependencies"]
    with (ROOT / "rust/adam_core_rs_spice/Cargo.toml").open("rb") as source:
        spice_dependencies = tomllib.load(source)["dependencies"]
    assert "faer" not in coords_dependencies
    assert spice_dependencies["faer"] == {
        "version": "0.22",
        "default-features": False,
        "features": ["std", "linalg", "rayon"],
    }

    workflow = (ROOT / ".github/workflows/rust-crate-release-candidate.yml").read_text()
    header = workflow.split("\njobs:", 1)[0]
    assert header == check_pdm_ci_scripts.EXPECTED_RUST_CRATE_WORKFLOW_HEADER
    assert (
        check_pdm_ci_scripts._nonpublishing_workflow_security_failures(
            "Rust crate workflow", workflow
        )
        == []
    )
    assert 'PYTHON_PREVIEW_VERSION: "0.9.0"' in workflow
    assert 'RUST_PREVIEW_VERSION: "0.9.0"' in workflow
    assert workflow.count("Verify stable versions and exact internal pins") == 1
    assert "Verify preview versions and exact internal pins" not in workflow
    assert workflow.count("--channel stable") == 2
    assert "--channel preview" not in workflow
    assert workflow.count("publish_crate_archives.py") == 1
    assert "--execute" not in workflow
    assert "CARGO_REGISTRY_TOKEN" not in workflow
    assert "environment:" not in workflow
    assert "id-token:" not in workflow
    assert "permissions:\n  contents: read" in workflow
    assert "Verify clean no-lock Rust 1.87 consumer resolution" in workflow
    assert 'test ! -e "$consumer/Cargo.lock"' in workflow
    assert 'rustc --version | grep -F "rustc 1.87.0"' in workflow
    assert "clean Rust 1.87 consumer resolved faer std+linalg+rayon" in workflow
    for forbidden in ("ar_archive_writer", "npyz", "pest_stack_guard", "psm"):
        assert f'"{forbidden}"' in workflow
    assert 'faer feature "linalg"' in workflow
    assert 'faer feature "rayon"' in workflow
    assert 'faer feature "std"' in workflow
    assert 'faer feature "(default|npy|rand|sparse|sparse-linalg)"' in workflow
    assert 'cargo package -p "$crate" --locked' in workflow
    assert 'RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps' in workflow
    assert "Latest-stable Rust compatibility (non-authoritative)" in workflow
    setup_python = (
        "actions/setup-python@" "a26af69be951a213d495a4c3e4e4022e16d87065 # v5.6.0"
    )
    assert workflow.count("name: Set up supported PyO3 build interpreter") == 2
    assert workflow.count(f"uses: {setup_python}") == 2
    assert workflow.count('python-version: "3.14"') == 2
    package_job, latest_job = workflow.split("  latest-stable-compatibility:", 1)
    for job in (package_job, latest_job):
        assert job.count(setup_python) == 1
        assert job.count('python-version: "3.14"') == 1
        assert job.index(setup_python) < job.index("dtolnay/rust-toolchain@")
        assert job.index(setup_python) < job.index("cargo ")
    assert "PYO3_USE_ABI3_FORWARD_COMPATIBILITY" not in workflow
    assert "dtolnay/rust-toolchain@stable" in workflow
    assert "cargo test --workspace --locked --all-features" in workflow
    assert "--locked --no-default-features" in workflow
    assert 'test ! -e "$consumer/default/Cargo.lock"' in workflow
    assert 'test ! -e "$consumer/no-default/Cargo.lock"' in workflow
    assert 'adam_core = { path = "$GITHUB_WORKSPACE/rust/adam_core" }' in workflow
    assert "adam_core_rs_kernel_data = { path =" in workflow

    python_publisher = (ROOT / ".github/workflows/publish.yml").read_text()
    assert python_publisher.count("        default: 0.9.0") == 1
    assert 'RUST_PREVIEW_VERSION: "0.9.0"' in python_publisher
    assert "RUST_SOURCE_VERSION" not in python_publisher
    assert (
        hashlib.sha256(python_publisher.encode()).hexdigest()
        == check_pdm_ci_scripts.PROTECTED_WORKFLOW_SHA256["publish.yml"]
    )
    assert "testpypi" not in python_publisher.lower()
    assert "to pypi" in python_publisher
    assert "name: pypi" in python_publisher
    assert "prepare_pypi_upload.py" in python_publisher
    assert "packages-dir: upload-dist/" in python_publisher
    assert "skip-existing" not in python_publisher
    assert 'test "$GITHUB_REF" = "refs/tags/v$EXPECTED_VERSION"' in python_publisher
    assert (
        'test "$(jq -r .head_sha <<<"$RUN_JSON")" = "$EXPECTED_SHA"' in python_publisher
    )
    assert (
        'test "$(jq -r .name <<<"$RUN_JSON")" = "Release candidate wheel matrix"'
        in python_publisher
    )
    assert "build_release_wheel.py" not in python_publisher
    assert (
        "pypa/gh-action-pypi-publish@"
        "dc37677b2e1c63e2034f94d8a5b11f265b73ba33" in python_publisher
    )

    publisher = (ROOT / ".github/workflows/publish-crates.yml").read_text()
    assert (
        hashlib.sha256(publisher.encode()).hexdigest()
        == check_pdm_ci_scripts.PROTECTED_WORKFLOW_SHA256["publish-crates.yml"]
    )
    assert publisher.count("        default: 0.9.0") == 1
    assert 'PYTHON_SOURCE_VERSION: "0.9.0"' in publisher
    assert "environment: crates-io" in publisher
    assert publisher.count("--channel stable") == 3
    assert publisher.count("--execute") == 1
    assert "cargo package" not in publisher
    assert (
        "rust-lang/crates-io-auth-action@"
        "c6f97d42243bad5fab37ca0427f495c86d5b1a18" in publisher
    )
    assert 'test "$GITHUB_REF" = "refs/tags/v$EXPECTED_VERSION"' in publisher
    assert 'test "$(jq -r .head_sha <<<"$RUN_JSON")" = "$EXPECTED_SHA"' in publisher
    assert (
        'test "$(jq -r .name <<<"$RUN_JSON")" = "Rust crate release candidate"'
        in publisher
    )
    assert check_pdm_ci_scripts._stable_publication_failures() == []


def test_downstream_assist_build_patches_only_current_core_crates(
    tmp_path: Path,
) -> None:
    assert develop_downstream_adam_assist.PUBLIC_CORE_CRATES == (
        "adam_core",
        "adam_core_rs_autodiff",
        "adam_core_rs_coords",
        "adam_core_rs_kernel_data",
        "adam_core_rs_orbit_determination",
        "adam_core_rs_spice",
    )
    config, remove_cargo_dir = develop_downstream_adam_assist._write_core_patch(
        tmp_path
    )
    assert remove_cargo_dir
    source = config.read_text()
    assert source.startswith("[patch.crates-io]\n")
    for crate in develop_downstream_adam_assist.PUBLIC_CORE_CRATES:
        assert f"{crate} =" in source
        assert str(ROOT / "rust" / crate) in source

    with pytest.raises(SystemExit, match="refusing to replace"):
        develop_downstream_adam_assist._write_core_patch(tmp_path)

    config.unlink()
    config.parent.rmdir()


def _package(name: str, version: str, *, source: str | None = None) -> dict[str, str]:
    package = {"name": name, "version": version}
    if source is not None:
        package["source"] = source
    return package


def _core_packages(version: str) -> list[dict[str, str]]:
    return [
        _package(crate, version)
        for crate in develop_downstream_adam_assist.PUBLIC_CORE_CRATES
    ]


def _write_assist_lock(path: Path, packages: list[dict[str, str]]) -> bytes:
    lines = ["version = 4", ""]
    for package in packages:
        lines.append("[[package]]")
        for key, value in package.items():
            lines.append(f'{key} = "{value}"')
        lines.append("")
    contents = "\n".join(lines).encode()
    path.write_bytes(contents)
    return contents


def _write_assist_manifest(tmp_path: Path) -> tuple[Path, Path]:
    manifest = tmp_path / "rust" / "adam_assist_rs" / "Cargo.toml"
    manifest.parent.mkdir(parents=True)
    manifest.write_text('[package]\nname = "adam_assist"\nversion = "0.5.0"\n')
    return manifest, manifest.with_name("Cargo.lock")


def test_downstream_core_lock_refresh_is_one_targeted_transaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest, lock = _write_assist_manifest(tmp_path)
    before = [
        *_core_packages("0.6.0"),
        _package("unrelated", "1.0.0"),
        _package("zip", "2.4.2"),
    ]
    _write_assist_lock(lock, before)

    commands: list[list[str]] = []

    def fake_check_call(command: list[str], **_: object) -> None:
        commands.append(command)
        after = [
            *_core_packages("0.8.0"),
            _package("unrelated", "1.0.0"),
            _package("rawzip", "0.5.2"),
        ]
        _write_assist_lock(lock, after)

    monkeypatch.setattr(
        develop_downstream_adam_assist.shutil, "which", lambda _: "/cargo"
    )
    monkeypatch.setattr(
        develop_downstream_adam_assist.subprocess, "check_call", fake_check_call
    )
    monkeypatch.setattr(
        develop_downstream_adam_assist, "_current_core_version", lambda: "0.8.0"
    )

    develop_downstream_adam_assist._refresh_core_lock(tmp_path, {})

    expected = ["/cargo", "update", "--manifest-path", str(manifest)]
    for crate in develop_downstream_adam_assist.PUBLIC_CORE_CRATES:
        expected.extend(["--package", crate])
    assert commands == [expected]
    assert "--precise" not in commands[0]


def test_downstream_core_lock_generation_supports_initial_absence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest, lock = _write_assist_manifest(tmp_path)
    commands: list[list[str]] = []

    def fake_check_call(command: list[str], **_: object) -> None:
        commands.append(command)
        assert (tmp_path / ".cargo" / "config.toml").is_file()
        _write_assist_lock(lock, _core_packages("0.8.0"))

    monkeypatch.setattr(
        develop_downstream_adam_assist.shutil, "which", lambda _: "/cargo"
    )
    monkeypatch.setattr(
        develop_downstream_adam_assist.subprocess, "check_call", fake_check_call
    )
    monkeypatch.setattr(
        develop_downstream_adam_assist, "_current_core_version", lambda: "0.8.0"
    )

    prepared = develop_downstream_adam_assist._prepare_downstream(tmp_path, {})

    assert commands == [
        ["/cargo", "generate-lockfile", "--manifest-path", str(manifest)]
    ]
    assert prepared.original_lock is None
    assert lock.is_file()
    assert prepared.config.is_file()

    develop_downstream_adam_assist._restore_downstream(prepared)
    assert not lock.exists()
    assert not prepared.config.exists()
    assert not prepared.config.parent.exists()


@pytest.mark.parametrize(
    "mutation",
    ["missing", "duplicate", "registry-source", "wrong-version"],
)
def test_generated_lock_validation_failure_restores_initial_absence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutation: str,
) -> None:
    manifest, lock = _write_assist_manifest(tmp_path)
    generated = _core_packages("0.8.0")
    if mutation == "missing":
        generated.pop()
    elif mutation == "duplicate":
        generated.append(dict(generated[0]))
    elif mutation == "registry-source":
        generated[0]["source"] = "registry+https://github.com/rust-lang/crates.io-index"
    elif mutation == "wrong-version":
        generated[0]["version"] = "0.6.1"
    else:  # pragma: no cover - the parameter list is closed above
        raise AssertionError(mutation)

    def fake_check_call(command: list[str], **_: object) -> None:
        assert command == [
            "/cargo",
            "generate-lockfile",
            "--manifest-path",
            str(manifest),
        ]
        assert (tmp_path / ".cargo" / "config.toml").is_file()
        _write_assist_lock(lock, generated)

    monkeypatch.setattr(
        develop_downstream_adam_assist.shutil, "which", lambda _: "/cargo"
    )
    monkeypatch.setattr(
        develop_downstream_adam_assist.subprocess, "check_call", fake_check_call
    )
    monkeypatch.setattr(
        develop_downstream_adam_assist, "_current_core_version", lambda: "0.8.0"
    )

    with pytest.raises(SystemExit, match="exactly one local-path Core 0.8.0"):
        develop_downstream_adam_assist._prepare_downstream(tmp_path, {})

    assert not lock.exists()
    assert not (tmp_path / ".cargo" / "config.toml").exists()
    assert not (tmp_path / ".cargo").exists()


def test_patched_core_lock_verification_requires_one_local_aligned_package() -> None:
    valid = _core_packages("0.8.0")
    develop_downstream_adam_assist._verify_patched_core_packages(valid, "0.8.0")

    wrong_version = [dict(package) for package in valid]
    wrong_version[0]["version"] = "0.6.0"
    with pytest.raises(SystemExit, match="exactly one local-path Core 0.8.0"):
        develop_downstream_adam_assist._verify_patched_core_packages(
            wrong_version, "0.8.0"
        )

    registry_source = [dict(package) for package in valid]
    registry_source[0][
        "source"
    ] = "registry+https://github.com/rust-lang/crates.io-index"
    with pytest.raises(SystemExit, match="exactly one local-path Core 0.8.0"):
        develop_downstream_adam_assist._verify_patched_core_packages(
            registry_source, "0.8.0"
        )

    duplicate = [*valid, dict(valid[0])]
    with pytest.raises(SystemExit, match="exactly one local-path Core 0.8.0"):
        develop_downstream_adam_assist._verify_patched_core_packages(duplicate, "0.8.0")

    missing = valid[1:]
    with pytest.raises(SystemExit, match="exactly one local-path Core 0.8.0"):
        develop_downstream_adam_assist._verify_patched_core_packages(missing, "0.8.0")


def test_unrelated_lock_guard_allows_removals_but_rejects_added_versions() -> None:
    before = [
        *_core_packages("0.6.0"),
        _package("retained", "1.0.0"),
        _package("retained", "2.0.0"),
        _package("removed", "1.0.0"),
    ]
    accepted = [
        *_core_packages("0.8.0"),
        _package("retained", "1.0.0"),
        _package("rawzip", "0.5.2"),
    ]
    develop_downstream_adam_assist._reject_unrelated_version_additions(before, accepted)

    added_version = [*accepted, _package("retained", "3.0.0")]
    with pytest.raises(SystemExit, match="added unrelated package versions"):
        develop_downstream_adam_assist._reject_unrelated_version_additions(
            before, added_version
        )


def test_lock_guard_aligns_spicekit_only_to_the_core_lock() -> None:
    core_versions = develop_downstream_adam_assist._locked_versions(
        develop_downstream_adam_assist._locked_packages(ROOT / "Cargo.lock")
    )
    (spicekit_version,) = core_versions["spicekit"]
    before = [_package("spicekit", "0.2.2"), _package("retained", "1.0.0")]
    aligned = [
        _package("spicekit", spicekit_version),
        _package("retained", "1.0.0"),
    ]
    develop_downstream_adam_assist._reject_unrelated_version_additions(before, aligned)

    for changed in (
        [_package("spicekit", "99.0.0"), _package("retained", "1.0.0")],
        [*aligned, _package("retained", "2.0.0")],
    ):
        with pytest.raises(SystemExit, match="added unrelated package versions"):
            develop_downstream_adam_assist._reject_unrelated_version_additions(
                before, changed
            )


def test_existing_lock_unrelated_addition_restores_original_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest, lock = _write_assist_manifest(tmp_path)
    original = _write_assist_lock(
        lock,
        [*_core_packages("0.6.0"), _package("retained", "1.0.0")],
    )
    commands: list[list[str]] = []

    def fake_check_call(command: list[str], **_: object) -> None:
        commands.append(command)
        _write_assist_lock(
            lock,
            [
                *_core_packages("0.8.0"),
                _package("retained", "1.0.0"),
                _package("retained", "2.0.0"),
            ],
        )

    monkeypatch.setattr(
        develop_downstream_adam_assist.shutil, "which", lambda _: "/cargo"
    )
    monkeypatch.setattr(
        develop_downstream_adam_assist.subprocess, "check_call", fake_check_call
    )
    monkeypatch.setattr(
        develop_downstream_adam_assist, "_current_core_version", lambda: "0.8.0"
    )

    with pytest.raises(SystemExit, match="added unrelated package versions"):
        develop_downstream_adam_assist._prepare_downstream(tmp_path, {})

    expected = ["/cargo", "update", "--manifest-path", str(manifest)]
    for crate in develop_downstream_adam_assist.PUBLIC_CORE_CRATES:
        expected.extend(["--package", crate])
    assert commands == [expected]
    assert lock.read_bytes() == original
    assert not (tmp_path / ".cargo" / "config.toml").exists()
    assert not (tmp_path / ".cargo").exists()


def test_downstream_prepare_restores_lock_and_config_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, lock = _write_assist_manifest(tmp_path)
    original = _write_assist_lock(lock, _core_packages("0.6.0"))

    def fake_refresh(repo: Path, env: dict[str, str], paths: tuple[Path, Path]) -> None:
        assert repo == tmp_path
        assert env == {"TEST": "1"}
        assert paths[1] == lock
        lock.write_bytes(b"temporary lock")
        raise RuntimeError("refresh failed")

    monkeypatch.setattr(
        develop_downstream_adam_assist, "_refresh_core_lock", fake_refresh
    )
    with pytest.raises(RuntimeError, match="refresh failed"):
        develop_downstream_adam_assist._prepare_downstream(tmp_path, {"TEST": "1"})

    assert lock.read_bytes() == original
    assert not (tmp_path / ".cargo" / "config.toml").exists()
    assert not (tmp_path / ".cargo").exists()


def test_downstream_prepare_restores_absent_lock_and_config_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, lock = _write_assist_manifest(tmp_path)

    def fake_refresh(repo: Path, env: dict[str, str], paths: tuple[Path, Path]) -> None:
        assert repo == tmp_path
        assert env == {"TEST": "1"}
        assert paths[1] == lock
        lock.write_bytes(b"temporary lock")
        raise RuntimeError("refresh failed")

    monkeypatch.setattr(
        develop_downstream_adam_assist, "_refresh_core_lock", fake_refresh
    )
    with pytest.raises(RuntimeError, match="refresh failed"):
        develop_downstream_adam_assist._prepare_downstream(tmp_path, {"TEST": "1"})

    assert not lock.exists()
    assert not (tmp_path / ".cargo" / "config.toml").exists()
    assert not (tmp_path / ".cargo").exists()


def test_downstream_prepare_can_restore_successful_temporary_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, lock = _write_assist_manifest(tmp_path)
    original = _write_assist_lock(lock, _core_packages("0.6.0"))

    def fake_refresh(repo: Path, env: dict[str, str], paths: tuple[Path, Path]) -> None:
        assert repo == tmp_path
        assert env == {}
        assert paths[1] == lock
        lock.write_bytes(b"temporary lock")

    monkeypatch.setattr(
        develop_downstream_adam_assist, "_refresh_core_lock", fake_refresh
    )
    prepared = develop_downstream_adam_assist._prepare_downstream(tmp_path, {})
    assert lock.read_bytes() == b"temporary lock"
    assert prepared.config.exists()

    develop_downstream_adam_assist._restore_downstream(prepared)
    assert lock.read_bytes() == original
    assert not prepared.config.exists()
    assert not prepared.config.parent.exists()


def test_develop_restores_lock_and_config_when_maturin_returns_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, lock = _write_assist_manifest(tmp_path)
    original = _write_assist_lock(lock, _core_packages("0.6.0"))

    def fake_refresh(repo: Path, env: dict[str, str], paths: tuple[Path, Path]) -> None:
        assert repo == tmp_path
        assert "CARGO_NET_GIT_FETCH_WITH_CLI" in env
        assert paths[1] == lock
        lock.write_bytes(b"temporary lock")

    class PipCheck:
        returncode = 0

    monkeypatch.setenv("ADAM_ASSIST_RUST_REPO", str(tmp_path))
    monkeypatch.setattr(
        develop_downstream_adam_assist, "_refresh_core_lock", fake_refresh
    )
    monkeypatch.setattr(
        develop_downstream_adam_assist.shutil, "which", lambda _: "/maturin"
    )
    monkeypatch.setattr(
        develop_downstream_adam_assist.subprocess,
        "run",
        lambda *args, **kwargs: PipCheck(),
    )
    monkeypatch.setattr(
        develop_downstream_adam_assist.subprocess,
        "call",
        lambda *args, **kwargs: 17,
    )

    assert develop_downstream_adam_assist.main([]) == 17
    assert lock.read_bytes() == original
    assert not (tmp_path / ".cargo" / "config.toml").exists()
    assert not (tmp_path / ".cargo").exists()


def test_prepare_only_cli_leaves_generated_lock_and_patch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest, lock = _write_assist_manifest(tmp_path)
    commands: list[list[str]] = []

    def fake_check_call(command: list[str], **_: object) -> None:
        commands.append(command)
        _write_assist_lock(lock, _core_packages("0.8.0"))

    monkeypatch.setenv("ADAM_ASSIST_RUST_REPO", str(tmp_path))
    monkeypatch.setattr(
        develop_downstream_adam_assist.shutil, "which", lambda _: "/cargo"
    )
    monkeypatch.setattr(
        develop_downstream_adam_assist.subprocess, "check_call", fake_check_call
    )
    monkeypatch.setattr(
        develop_downstream_adam_assist, "_current_core_version", lambda: "0.8.0"
    )

    assert develop_downstream_adam_assist.main(["--prepare-only"]) == 0
    assert commands == [
        ["/cargo", "generate-lockfile", "--manifest-path", str(manifest)]
    ]
    assert lock.is_file()
    assert (tmp_path / ".cargo" / "config.toml").is_file()


def test_prepare_only_cli_dispatches_without_maturin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_assist_manifest(tmp_path)[1].write_text("version = 4\n")
    calls: list[tuple[Path, dict[str, str]]] = []

    def fake_prepare(
        repo: Path,
        env: dict[str, str],
        paths: tuple[Path, Path],
    ) -> develop_downstream_adam_assist.PreparedDownstream:
        assert paths[0].name == "Cargo.toml"
        assert paths[1].name == "Cargo.lock"
        calls.append((repo, env))
        return develop_downstream_adam_assist.PreparedDownstream(
            tmp_path / ".cargo/config.toml", True, tmp_path / "Cargo.lock", b""
        )

    def unexpected_maturin_lookup(_: str) -> str:
        raise AssertionError("prepare-only must not look up maturin")

    monkeypatch.setenv("ADAM_ASSIST_RUST_REPO", str(tmp_path))
    monkeypatch.setenv("CARGO_NET_GIT_FETCH_WITH_CLI", "preserved")
    monkeypatch.setattr(
        develop_downstream_adam_assist, "_prepare_downstream", fake_prepare
    )
    monkeypatch.setattr(
        develop_downstream_adam_assist.shutil,
        "which",
        unexpected_maturin_lookup,
    )

    assert develop_downstream_adam_assist.main(["--prepare-only"]) == 0
    assert len(calls) == 1
    assert calls[0][0] == tmp_path
    assert calls[0][1]["CARGO_NET_GIT_FETCH_WITH_CLI"] == "preserved"


def test_rust_develop_refreshes_version_and_explains_stale_extensions() -> None:
    pyproject_path = ROOT / "pyproject.toml"
    pyproject = pyproject_path.read_text()
    with pyproject_path.open("rb") as source:
        test_dependencies = tomllib.load(source)["dependency-groups"]["test"]
    assert not any(
        dependency.startswith("adam-assist") for dependency in test_dependencies
    )
    assert "mpc-obscodes==2026.4.18" in test_dependencies

    writer = '"pdm run wheel-version"'
    builder = '"maturin develop --manifest-path rust/adam_core_py/Cargo.toml --release"'
    assert pyproject.index(writer) < pyproject.index(builder)

    rust_api = (ROOT / "src/adam_core/_rust/api.py").read_text()
    assert "pdm install -G test && pdm run rust-develop" in rust_api


def test_rust_ci_is_reproducible_and_downstream_sources_are_exact() -> None:
    workflows = ROOT / ".github/workflows"
    normal_ci = (workflows / "pip-build-lint-test-coverage.yml").read_text()
    crate_ci = (workflows / "rust-crate-release-candidate.yml").read_text()
    nightly = (workflows / "nightly-rust-benchmark.yml").read_text()
    release_matrix = (workflows / "release-candidate-wheel-matrix.yml").read_text()
    tier1 = (workflows / "tier1-dependent-smoke.yml").read_text()

    assert "dtolnay/rust-toolchain@1.87.0" in normal_ci
    assert "components: rustfmt, clippy" in normal_ci
    assert normal_ci.count("python-version: [ '3.11', '3.12', '3.13', '3.14' ]") == 1
    assert "dtolnay/rust-toolchain@1.87.0" in crate_ci
    assert "components: rustfmt, clippy" in crate_ci
    assert "dtolnay/rust-toolchain@1.87.0" in tier1
    assert "adam_assist_ref:" not in release_matrix
    assert "ADAM_ASSIST_REF" not in release_matrix
    tier1_trigger = tier1.split("permissions:", 1)[0]
    assert "workflow_dispatch:" in tier1_trigger
    assert "pull_request:" not in tier1_trigger
    assert "schedule:" not in tier1_trigger
    assert "adam_assist_ref:" in tier1_trigger
    assert "required: true" in tier1_trigger
    assert "c06164a18e8d90d8bf83d7ab58e479dc97e1be41" not in tier1
    assert "ADAM_ASSIST_REF: ${{ inputs.adam_assist_ref }}" in tier1
    assert "ref: ${{ env.ADAM_ASSIST_REF }}" in tier1
    assert "repository: B612-Asteroid-Institute/adam-assist" in tier1
    assert tier1.count('[[ "$ADAM_ASSIST_REF" =~ ^[0-9a-f]{40}$ ]]') == 1
    assert 'test "$(git -C dependent rev-parse HEAD)" = "$ADAM_ASSIST_REF"' in tier1
    syntax_name = "Validate requested dependent revision syntax"
    checkout_name = "Checkout requested dependent revision"
    revision_name = "Verify exact dependent revision"
    install_name = "Install test and exact build dependencies"
    metadata_name = "Verify dependent declares Core 0.9 compatibility"
    assert (
        tier1.index(syntax_name)
        < tier1.index(checkout_name)
        < tier1.index(revision_name)
    )
    assert tier1.index(install_name) < tier1.index(metadata_name)
    metadata_start = tier1.index(metadata_name)
    metadata_end = tier1.index("\n      - name:", metadata_start)
    metadata_block = tier1[metadata_start:metadata_end]
    assert "pdm run python - <<'PY'" in metadata_block
    assert "\n          python - <<'PY'" not in metadata_block
    assert 'Version("0.9.0") in core[0].specifier' in metadata_block
    assert "dependent/pyproject.toml" in metadata_block
    assert "adam-assist" not in normal_ci
    assert "adam_assist" not in normal_ci
    assert "adam-assist" not in nightly
    assert "adam_assist" not in nightly
    assert "adam-assist" not in release_matrix
    assert "adam_assist" not in release_matrix
    assert "Run Core wheel acceptance" in release_matrix
    assert "run_core_wheel_acceptance.py" in release_matrix
    assert '--expected-python "${{ matrix.python-version }}"' in release_matrix
    assert "<<'PY'" not in release_matrix
    assert release_matrix.count("rust-toolchain: 1.87.0") == 0
    assert "python -m pip install --no-deps -e dependent" in tier1
    assert "jpl-small-bodies-de441-n16==2021.3.31.1" in tier1
    builder_name = "Build reference propagator in the Core test environment"
    preparer_name = "Prepare compatible ASSIST lock for dependent install"
    installer_name = "Install dependent and adam_core wheel"
    assert builder_name in tier1
    assert tier1.index(builder_name) < tier1.index(preparer_name)
    assert tier1.index(preparer_name) < tier1.index(installer_name)
    assert "ADAM_ASSIST_RUST_REPO: ${{ github.workspace }}/dependent" in tier1
    assert "run: pdm run assist-rust-develop" in tier1
    helper_command = (
        "python migration/scripts/develop_downstream_adam_assist.py --prepare-only"
    )
    assert tier1.count(helper_command) == 1
    assert "_write_core_patch" not in tier1
    assert "Verify Core test environment candidate installations" in tier1
    assert 'test_python="$(pdm info --python)"' in tier1
    assert (
        tier1.count('assert version("adam-core") == adam_core.__version__ == "0.9.0"')
        == 2
    )
    assert tier1.count('assert version("adam-assist") == assist_version') == 2
    assert 'assist_version == "0.5.0"' not in tier1
    assert tier1.count("-m pip check") == 2
    assert "Run Core integration tests with the reference propagator" in tier1
    assert "for test_path in \\" in tier1
    assert 'pdm run test -- "$test_path"' in tier1
    for test_path in (
        "src/adam_core/propagator/tests/test_propagator.py",
        "src/adam_core/propagator/tests/test_space_ephemeris.py",
        "src/adam_core/dynamics/tests/test_impact_viz_data.py",
        "src/adam_core/dynamics/tests/test_lambert.py",
        "src/adam_core/orbit_determination/tests/test_differential_correction.py",
        "src/adam_core/orbit_determination/tests/test_iod.py",
        "src/adam_core/orbit_determination/tests/test_least_squares.py",
        "src/adam_core/orbit_determination/tests/test_od.py",
        "src/adam_core/orbits/tests/test_oem.py",
        "src/adam_core/orbits/tests/test_spice_kernel.py",
    ):
        assert test_path in tier1

    downstream_builder = (
        ROOT / "migration/scripts/develop_downstream_adam_assist.py"
    ).read_text()
    assert "[patch.crates-io]" in downstream_builder
    for crate in (
        "adam_core",
        "adam_core_rs_autodiff",
        "adam_core_rs_coords",
        "adam_core_rs_kernel_data",
        "adam_core_rs_orbit_determination",
        "adam_core_rs_spice",
    ):
        assert crate in downstream_builder
    assert "refusing to replace downstream Cargo config" in downstream_builder
    assert '"--prepare-only"' in downstream_builder
    assert '"--precise"' not in downstream_builder
    assert 'command.extend(["--package", crate])' in downstream_builder
    assert "original_lock" in downstream_builder
    assert "_restore_downstream(prepared)" in downstream_builder
    assert "Prepare compatible ASSIST lock for Core candidate" not in release_matrix
    assert helper_command not in release_matrix
    assert "[patch.crates-io]" not in release_matrix
    assert 'version("adam-core") == adam_core.__version__ == "0.9.0"' in tier1

    coords_manifest = (ROOT / "rust/adam_core_rs_coords/Cargo.toml").read_text()
    native_module = (ROOT / "rust/adam_core_py/src/lib.rs").read_text()
    packaging_notes = (ROOT / "migration/packaging.md").read_text()
    release_notes = (ROOT / "docs/source/getting_started/releasing.rst").read_text()
    assert 'uuid = "=1.26.1"' in coords_manifest
    core_lock_versions = develop_downstream_adam_assist._locked_versions(
        develop_downstream_adam_assist._locked_packages(ROOT / "Cargo.lock")
    )
    assert core_lock_versions["uuid"] == {"1.26.1"}
    assert "#[pymodule(gil_used = true)]" in native_module
    for documentation in (packaging_notes, release_notes):
        assert "Arrow 58" in documentation
        assert "0.8.0" in documentation
        assert "0.9.0" in documentation
    release_order = release_notes.split("Release order\n-------------\n", 1)[1]
    assert "adam_assist_ref" not in release_order
    assert "B612-Asteroid-Institute/adam-assist" in release_order
    first_release_step = release_order.split("#.", 1)[1].lstrip()
    assert first_release_step.startswith("accept the exact 0.9.0 source candidate")
    assert "B612 Asteroid Institute release-owner" in release_notes
    assert 'version("adam-assist") == assist_version' in tier1

    for workflow in workflows.glob("*.yml"):
        source = workflow.read_text()
        if "dtolnay/rust-toolchain@" not in source:
            continue
        if workflow.name == "rust-crate-release-candidate.yml":
            assert "dtolnay/rust-toolchain@stable" in source
        else:
            assert "dtolnay/rust-toolchain@stable" not in source, workflow.name
        assert "dtolnay/rust-toolchain@1.87.0" in source, workflow.name
        assert "components: rustfmt, clippy" in source, workflow.name
