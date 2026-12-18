# python/tests/test_delete_recursive_guard_227.py
#
# SPDX-License-Identifier: Apache-2.0 OR MIT
"""delete(uri, recursive=True) needs force=True or a `*` in the URI (#227); never a prompt."""

import subprocess
import sys

import pytest
import s3dlio


@pytest.fixture()
def tree(tmp_path):
    d = tmp_path / "d"
    (d / "sub").mkdir(parents=True)
    (d / "f1").write_bytes(b"1")
    (d / "sub" / "g").write_bytes(b"3")
    return d


def alive(d):
    return (d / "f1").exists() and (d / "sub" / "g").exists()


def test_recursive_without_intent_is_refused_and_deletes_nothing(tree):
    with pytest.raises(RuntimeError) as e:
        s3dlio.delete(f"file://{tree}/", recursive=True)
    assert "force=True" in str(e.value) and f"'file://{tree}/*'" in str(e.value)
    assert alive(tree)


def test_refusal_never_reads_stdin(tree):
    code = (
        "import s3dlio,sys\n"
        "try:\n s3dlio.delete(sys.argv[1], recursive=True)\n"
        "except RuntimeError as e:\n print('REFUSED')\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code, f"file://{tree}/"],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60,
    )
    assert "REFUSED" in out.stdout, out
    assert alive(tree)


def test_force_allows(tree):
    s3dlio.delete(f"file://{tree}/", recursive=True, force=True)
    assert not (tree / "f1").exists() and not (tree / "sub" / "g").exists()


def test_star_allows_and_crosses_levels(tree):
    s3dlio.delete(f"file://{tree}/*", recursive=True)
    assert not (tree / "f1").exists() and not (tree / "sub" / "g").exists()


def test_force_without_recursive_changes_nothing(tree):
    s3dlio.delete(f"file://{tree}/f1", force=True)
    assert not (tree / "f1").exists() and (tree / "sub" / "g").exists()

