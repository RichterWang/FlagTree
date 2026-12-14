# Copyright 2025-     FlagOS Contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Packaging contract: versions, the triton shim wheel and the mixed-install guard.

The modules under test are loaded by path. ``python.setup_tools`` cannot be
imported here because its package ``__init__`` pulls in ``setup_helper``, which
downloads third-party dependencies at import time.
"""

import hashlib
import importlib.util
import zipfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]


def _load(relative_path, module_name):
    spec = importlib.util.spec_from_file_location(module_name, REPO_ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


version_mod = _load("python/setup_tools/version.py", "flagtree_setup_version")
shim_mod = _load("python/setup_tools/shim_wheel.py", "flagtree_shim_wheel")
check_mod = _load("python/triton/_flagtree_install_check.py", "flagtree_install_check")

HASH_FN = lambda: "+gitdeadbeef"  # noqa: E731
ENV_VARS = ("FLAGTREE_WHEEL_NAME", "FLAGTREE_WHEEL_VERSION", "FLAGTREE_SHIM_VERSION", "FLAGTREE_RELEASE_VERSION",
            "FLAGTREE_BACKEND", "FLAGTREE_CHIP", "FLAGTREE_TRITON_SHIMS", "FLAGTREE_PYPI_KEY",
            "FLAGTREE_ALLOW_MIXED_TRITON")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def _accept_key(monkeypatch, key="unit-test-key"):
    """Make the release gate accept ``key`` without hardcoding the real one."""
    monkeypatch.setattr(version_mod, "_PYPI_KEY_MD5", hashlib.md5(key.encode()).hexdigest())
    monkeypatch.setenv("FLAGTREE_PYPI_KEY", key)


def _release(monkeypatch, release="0.8.0", backend="", chip=""):
    _accept_key(monkeypatch)
    monkeypatch.setenv("FLAGTREE_RELEASE_VERSION", release)
    monkeypatch.setenv("FLAGTREE_BACKEND", backend)
    monkeypatch.setenv("FLAGTREE_CHIP", chip)


TRITON_MM = ".".join(version_mod.get_triton_version().split(".")[:2])

# --- the real wheel -----------------------------------------------------------


def test_default_name_is_flagtree():
    assert version_mod.get_wheel_name() == "flagtree"


def test_flagtree_version_keeps_the_published_format(monkeypatch):
    """`<release>+<backend><chip><triton major.minor>`, as the CD always published."""
    _release(monkeypatch, backend="iluvatar")
    assert version_mod.get_flagtree_version(HASH_FN) == f"0.8.0+iluvatar{TRITON_MM}"
    _release(monkeypatch, backend="enflame", chip="gcu300")
    assert version_mod.get_flagtree_version(HASH_FN) == f"0.8.0+enflamegcu300{TRITON_MM}"


def test_default_build_has_no_local_label(monkeypatch):
    _release(monkeypatch)
    assert version_mod.get_flagtree_version(HASH_FN) == "0.8.0"


def test_flagtree_version_override_wins(monkeypatch):
    _accept_key(monkeypatch)
    monkeypatch.setenv("FLAGTREE_WHEEL_VERSION", "9.9.9+custom")
    assert version_mod.get_flagtree_version(HASH_FN) == "9.9.9+custom"


# --- the release gate ---------------------------------------------------------


def test_missing_key_stamps_the_commit_hash(monkeypatch):
    monkeypatch.setenv("FLAGTREE_RELEASE_VERSION", "0.8.0")
    monkeypatch.setenv("FLAGTREE_BACKEND", "iluvatar")
    assert version_mod.get_flagtree_version(HASH_FN) == f"0.8.0+iluvatar{TRITON_MM}.gitdeadbeef"
    assert version_mod.get_shim_version("triton", HASH_FN).endswith("+flagtree0.8.0.iluvatar.gitdeadbeef")


def test_release_gate_is_idempotent():
    once = version_mod.apply_release_gate("3.6.0+flagtree0.8.0.iluvatar", HASH_FN)
    assert once == "3.6.0+flagtree0.8.0.iluvatar.gitdeadbeef"
    assert version_mod.apply_release_gate(once, HASH_FN) == once


def test_release_gate_opens_a_local_label_when_absent():
    assert version_mod.apply_release_gate("0.8.0", HASH_FN) == "0.8.0+gitdeadbeef"


# --- the shim version and pins -------------------------------------------------


def test_shim_public_part_is_the_triton_line(monkeypatch):
    _release(monkeypatch, backend="iluvatar")
    assert version_mod.get_shim_version("triton", HASH_FN) == version_mod.get_triton_version() + \
        "+flagtree0.8.0.iluvatar"


def test_shim_release_marker_is_mirrored_onto_the_public_part(monkeypatch):
    _release(monkeypatch, release="0.8.0rc1", backend="iluvatar")
    assert version_mod.get_shim_version("triton", HASH_FN) == version_mod.get_triton_version() + \
        "rc1+flagtree0.8.0rc1.iluvatar"


def test_shim_version_override_wins(monkeypatch):
    _accept_key(monkeypatch)
    monkeypatch.setenv("FLAGTREE_SHIM_VERSION", "3.6.0+flagtree0.8.0.amd")
    assert version_mod.get_shim_version("triton", HASH_FN) == "3.6.0+flagtree0.8.0.amd"


def test_shim_requirements_only_for_release_builds(monkeypatch):
    _release(monkeypatch, backend="iluvatar")
    assert version_mod.get_shim_requirements(HASH_FN) == []
    monkeypatch.setenv("FLAGTREE_TRITON_SHIMS", "1")
    assert version_mod.get_shim_requirements(HASH_FN) == [
        f"triton=={version_mod.get_triton_version()}+flagtree0.8.0.iluvatar"
    ]


@pytest.mark.parametrize("value, enabled", [("", False), ("0", False), ("false", False), ("off", False), ("1", True),
                                            ("true", True), ("ON", True), ("yes", True)])
def test_switch_values(monkeypatch, value, enabled):
    """The workflow passes the boolean input through as `true` / `false`."""
    monkeypatch.setenv("FLAGTREE_TRITON_SHIMS", value)
    assert version_mod.shims_enabled() is enabled


def test_version_cli_flag_overrides_the_environment(monkeypatch, capsys):
    monkeypatch.setenv("FLAGTREE_TRITON_SHIMS", "0")
    version_mod.main(["--triton-shims", "--shims-enabled"])
    assert capsys.readouterr().out.strip() == "true"
    version_mod.main(["--no-triton-shims", "--shims-enabled"])
    assert capsys.readouterr().out.strip() == "false"
    version_mod.main(["--no-triton-shims", "--shim-requirements"])
    assert capsys.readouterr().out == ""


@pytest.fixture
def shim_cli(monkeypatch):
    """Run shim_wheel.main against the module the tests patch, with a fixed hash."""
    monkeypatch.setattr(shim_mod, "_load_version_module", lambda: version_mod)
    monkeypatch.setattr(version_mod, "git_commit_hash", HASH_FN)
    return shim_mod.main


def test_shim_builder_follows_the_switch(monkeypatch, tmp_path, capsys, shim_cli):
    _release(monkeypatch, backend="iluvatar")
    shim_cli(["-d", str(tmp_path / "off")])
    assert not (tmp_path / "off").exists() or not list((tmp_path / "off").iterdir())
    assert "nothing to build" in capsys.readouterr().err

    shim_cli(["--triton-shims", "-d", str(tmp_path / "on")])
    built = [p.name for p in (tmp_path / "on").iterdir()]
    assert built == [f"triton-{version_mod.get_shim_version('triton', HASH_FN)}-py3-none-any.whl"]


def test_pin_and_shim_agree(monkeypatch, tmp_path, shim_cli):
    """Whatever the switch says, the pin and the built shim match."""
    _release(monkeypatch, backend="iluvatar")
    for value in ("0", "1"):
        monkeypatch.setenv("FLAGTREE_TRITON_SHIMS", value)
        out = tmp_path / value
        shim_cli(["-d", str(out)])
        built = sorted(p.name.split("-py3-none-any")[0] for p in out.iterdir()) if out.exists() else []
        pinned = sorted(r.replace("==", "-") for r in version_mod.get_shim_requirements(HASH_FN))
        assert built == pinned


def test_every_backend_shims_triton_by_default():
    for backend in ("", "amd", "iluvatar", "mthreads", "unknown"):
        assert version_mod.get_shim_names(backend) == ("triton", )


def test_shims_satisfy_a_plain_triton_pin_and_pin_themselves(monkeypatch):
    specifiers = pytest.importorskip("packaging.specifiers")
    versions = pytest.importorskip("packaging.version")
    triton_line = version_mod.get_triton_version()
    for backend in ("", "iluvatar", "mthreads"):
        _release(monkeypatch, backend=backend)
        shim = versions.Version(version_mod.get_shim_version("triton", HASH_FN))
        assert specifiers.SpecifierSet(f"=={triton_line}").contains(shim)  # torch / vLLM
        assert specifiers.SpecifierSet(f"=={shim}").contains(shim)  # flagtree's exact pin
        assert not specifiers.SpecifierSet(f"=={shim}").contains(versions.Version(triton_line))  # upstream


def test_prerelease_shim_does_not_satisfy_a_stable_pin(monkeypatch):
    specifiers = pytest.importorskip("packaging.specifiers")
    versions = pytest.importorskip("packaging.version")
    _release(monkeypatch, release="0.8.0.dev1")
    shim = versions.Version(version_mod.get_shim_version("triton", HASH_FN))
    assert not specifiers.SpecifierSet(f"=={version_mod.get_triton_version()}").contains(shim)


def test_every_composed_version_is_valid_pep440(monkeypatch):
    versions = pytest.importorskip("packaging.version")
    for release in ("0.8.0", "0.8.0.dev1", "0.8.0a1", "0.8.0rc1", "0.8.0.post1"):
        for backend, chip in (("", ""), ("iluvatar", ""), ("enflame", "gcu300")):
            _release(monkeypatch, release=release, backend=backend, chip=chip)
            versions.Version(version_mod.get_flagtree_version(HASH_FN))
            versions.Version(version_mod.get_shim_version("triton", HASH_FN))


# --- the shim wheel -----------------------------------------------------------


def test_shim_wheel_holds_only_its_dist_info(tmp_path):
    wheel = shim_mod.build_shim("triton", "3.6.0+flagtree0.8.0.amd", tmp_path, "flagtree==0.8.0+amd3.6")
    assert wheel.name == "triton-3.6.0+flagtree0.8.0.amd-py3-none-any.whl"
    with zipfile.ZipFile(wheel) as archive:
        names = sorted(archive.namelist())
        assert names == [
            "triton-3.6.0+flagtree0.8.0.amd.dist-info/METADATA",
            "triton-3.6.0+flagtree0.8.0.amd.dist-info/RECORD",
            "triton-3.6.0+flagtree0.8.0.amd.dist-info/WHEEL",
        ]
        metadata = archive.read("triton-3.6.0+flagtree0.8.0.amd.dist-info/METADATA").decode()
    assert "Name: triton\n" in metadata
    assert "Version: 3.6.0+flagtree0.8.0.amd\n" in metadata
    # The shim must never depend on flagtree: pip would then install it after
    # FlagTree and the upstream uninstall it triggers would delete our files.
    headers = metadata.split("\n\n", 1)[0].splitlines()
    assert not [line for line in headers if line.startswith("Requires-Dist:")]


def test_shim_wheel_record_matches_its_contents(tmp_path):
    import base64
    wheel = shim_mod.build_shim("triton", "3.6.0+flagtree0.8.0", tmp_path)
    with zipfile.ZipFile(wheel) as archive:
        record = archive.read("triton-3.6.0+flagtree0.8.0.dist-info/RECORD").decode().splitlines()
        for line in record:
            path, digest, size = line.split(",")
            if path.endswith("/RECORD"):
                assert digest == "" and size == ""
                continue
            data = archive.read(path)
            expected = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
            assert digest == "sha256=" + expected and int(size) == len(data)


def test_shim_wheel_is_reproducible(tmp_path):
    first = shim_mod.build_shim("triton", "3.6.0+flagtree0.8.0", tmp_path / "a").read_bytes()
    second = shim_mod.build_shim("triton", "3.6.0+flagtree0.8.0", tmp_path / "b").read_bytes()
    assert first == second


def test_shim_wheel_name_is_escaped(tmp_path):
    wheel = shim_mod.build_shim("pytorch-triton-rocm", "3.6.0+flagtree0.8.0.amd", tmp_path)
    assert wheel.name == "pytorch_triton_rocm-3.6.0+flagtree0.8.0.amd-py3-none-any.whl"


# --- the mixed-install guard --------------------------------------------------


def test_shim_record_is_recognised():
    assert check_mod.is_shim([
        "triton-3.6.0+flagtree0.8.0.dist-info/METADATA",
        "triton-3.6.0+flagtree0.8.0.dist-info/RECORD",
    ])


@pytest.mark.parametrize(
    "files",
    [
        ["triton-3.6.0.dist-info/METADATA", "triton/__init__.py"],
        ["triton-3.8.0.dist-info/METADATA", "__editable__.triton-3.8.0.pth"],
        ["triton-3.6.0.dist-info/METADATA", "../../../bin/proton"],
        None,
    ],
)
def test_real_owners_are_not_shims(files):
    assert not check_mod.is_shim(files)


def test_single_owner_is_accepted():
    check_mod.check_install(owners=[("flagtree", "0.8.0+amd3.6", True)])


def test_no_owner_is_accepted():
    check_mod.check_install(owners=[])


def test_mixed_install_raises_and_keeps_flagtree():
    owners = [("flagtree", "0.8.0+amd3.6", True), ("triton", "3.6.0", True)]
    with pytest.raises(RuntimeError) as excinfo:
        check_mod.check_install(owners=owners)
    message = str(excinfo.value)
    assert "pip uninstall -y triton\n" in message
    assert "pip install --force-reinstall flagtree==0.8.0+amd3.6" in message


def test_mixed_install_without_flagtree_names_all():
    owners = [("triton", "3.6.0", True), ("pytorch-triton-rocm", "3.6.0", False)]
    with pytest.raises(RuntimeError) as excinfo:
        check_mod.check_install(owners=owners)
    assert "pip uninstall -y triton pytorch-triton-rocm" in str(excinfo.value)


def test_mixed_install_bypass_downgrades_to_warning(monkeypatch):
    monkeypatch.setenv("FLAGTREE_ALLOW_MIXED_TRITON", "1")
    owners = [("flagtree", "0.8.0", True), ("triton", "3.6.0", False)]
    with pytest.warns(RuntimeWarning, match="more than one installed distribution"):
        check_mod.check_install(owners=owners)


def test_collect_owners_runs_against_the_real_environment():
    """Smoke test: the metadata lookup must never raise, whatever is installed."""
    for name, version, owns in check_mod.collect_owners():
        assert isinstance(name, str) and isinstance(version, str) and isinstance(owns, bool)
