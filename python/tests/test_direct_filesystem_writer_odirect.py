# python/tests/test_direct_filesystem_writer_odirect.py
#
# SPDX-License-Identifier: Apache-2.0 OR MIT
"""create_direct_filesystem_writer must open its file with O_DIRECT (#311).

The factory used to build its store with the default (buffered) config, so every byte went
through the page cache even for a direct:// URI. The open file descriptor of the writer is
found under /proc/self/fd and its O_DIRECT flag checked, and the bytes are verified after
finalize(), including an unaligned last chunk (the padded-tail path).

``S3DLIO_TEST_DIR`` names a directory on a file system that supports O_DIRECT (not tmpfs);
the test is skipped, with a reason, when the directory refuses it, unless
S3DLIO_REQUIRE_ODIRECT_TESTS=1 (CI), which makes the skip a failure (see conftest.py).

    uv run --no-project --isolated --with <wheel> --with pytest \
        python -m pytest python/tests/test_direct_filesystem_writer_odirect.py -v
"""

import fcntl
import os
import shutil
import tempfile

import pytest
import s3dlio

PAGE = 4096


def _supports_odirect(path):
    probe = os.path.join(path, ".odirect-probe")
    try:
        fd = os.open(probe, os.O_CREAT | os.O_WRONLY | os.O_DIRECT, 0o644)
    except OSError:
        return False
    os.close(fd)
    os.unlink(probe)
    return True


@pytest.fixture()
def scratch():
    base = os.environ.get("S3DLIO_TEST_DIR") or None
    path = tempfile.mkdtemp(prefix="directwriter311-", dir=base)
    try:
        if not _supports_odirect(path):
            pytest.skip(f"{path} does not support O_DIRECT (tmpfs?); set S3DLIO_TEST_DIR")
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def _open_flags(target):
    """fcntl(F_GETFL) of this process's open descriptor for `target`, or None."""
    for name in os.listdir("/proc/self/fd"):
        try:
            if os.readlink(f"/proc/self/fd/{name}") == target:
                return fcntl.fcntl(int(name), fcntl.F_GETFL)
        except OSError:
            continue
    return None


def test_direct_uri_writer_uses_o_direct_and_keeps_bytes(scratch):
    target = os.path.join(scratch, "w.bin")
    data = bytes((i * 7) % 251 for i in range(PAGE + 100))  # aligned part + unaligned tail
    w = s3dlio.create_direct_filesystem_writer(f"direct://{target}")
    w.write_chunk(data[:PAGE])
    flags = _open_flags(target)
    assert flags is not None, "writer's open file descriptor not found"
    assert flags & os.O_DIRECT, f"file was not opened with O_DIRECT (flags={flags:#o})"
    w.write_chunk(data[PAGE:])
    w.finalize()
    with open(target, "rb") as f:
        assert f.read() == data
    assert os.path.getsize(target) == len(data)
