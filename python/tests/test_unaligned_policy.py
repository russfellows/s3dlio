#!/usr/bin/env python3
#
# SPDX-License-Identifier: Apache-2.0 OR MIT
# SPDX-FileCopyrightText: 2025 Russ Fellows <russ.fellows@gmail.com>
"""S3DLIO_DIRECT_IO_UNALIGNED and generate_into_buffer()."""

import os
import subprocess
import sys
import tempfile

import pytest
import s3dlio

SIZE = 1 << 20
FILLER = 0x5A


def buffers():
    """A buffer that starts on a page, and the same memory from one byte further."""
    whole = s3dlio.aligned_buffer(SIZE + 1)
    view = memoryview(whole).cast("B")
    view[:] = bytes([FILLER]) * (SIZE + 1)
    return view[:SIZE], view[1:]


def test_error_refuses_an_unaligned_buffer_and_leaves_it(monkeypatch):
    monkeypatch.setenv("S3DLIO_DIRECT_IO_UNALIGNED", "error")
    aligned, unaligned = buffers()
    assert not s3dlio.is_page_aligned(unaligned)
    with pytest.raises(ValueError, match="S3DLIO_DIRECT_IO_UNALIGNED"):
        s3dlio.generate_into_buffer(unaligned)
    assert bytes(unaligned) == bytes([FILLER]) * SIZE
    assert s3dlio.generate_into_buffer(aligned) == SIZE
    assert bytes(aligned) != bytes([FILLER]) * SIZE


@pytest.mark.parametrize("policy", ["warn", "allow"])
def test_unaligned_buffers_are_filled_otherwise(monkeypatch, policy):
    monkeypatch.setenv("S3DLIO_DIRECT_IO_UNALIGNED", policy)
    _, unaligned = buffers()
    assert s3dlio.generate_into_buffer(unaligned) == SIZE
    assert bytes(unaligned) != bytes([FILLER]) * SIZE


def test_the_connectors_own_buffer_is_never_refused(tmp_path):
    """The S3 connector style writer uploads a buffer of its own: s3dlio's memory, not the
    caller's. In a process of its own, because a store reads the policy when it is made."""
    path = os.environ.get("S3DLIO_TEST_DIR", str(tmp_path))
    with tempfile.TemporaryDirectory(dir=path) as scratch:
        target = os.path.join(scratch, "checkpoint.bin")
        # The module needs torch only for two base classes.
        program = (
            "import sys, types\n"
            "try:\n"
            "    import torch.utils.data\n"
            "except ImportError:\n"
            "    data = types.ModuleType('torch.utils.data')\n"
            "    data.Dataset = data.IterableDataset = object\n"
            "    sys.modules['torch'] = types.ModuleType('torch')\n"
            "    sys.modules['torch.utils'] = types.ModuleType('torch.utils')\n"
            "    sys.modules['torch.utils.data'] = data\n"
            "from s3dlio.compat.s3torchconnector import S3Checkpoint\n"
            f"with S3Checkpoint().writer('direct://{target}') as w:\n"
            "    w.write(b'x' * 100000)\n"
        )
        env = dict(os.environ, S3DLIO_DIRECT_IO_UNALIGNED="error")
        done = subprocess.run(
            [sys.executable, "-c", program], env=env, capture_output=True, text=True
        )
        assert done.returncode == 0, done.stderr
        with open(target, "rb") as f:
            assert f.read() == b"x" * 100000


@pytest.mark.parametrize("logging", ["", "s3dlio.init_logging('warn')\n"])
def test_the_default_policy_warns_once_with_and_without_logging(tmp_path, logging):
    """`warn` must be seen by a program that never called init_logging()."""
    path = os.environ.get("S3DLIO_TEST_DIR", str(tmp_path))
    with tempfile.TemporaryDirectory(dir=path) as scratch:
        program = (
            "import s3dlio\n"
            + logging
            + "view = memoryview(s3dlio.aligned_buffer(100001)).cast('B')[1:]\n"
            + f"s3dlio.put_bytes('direct://{scratch}/a', view)\n"
            + f"s3dlio.put_bytes('direct://{scratch}/b', view)\n"
        )
        env = dict(os.environ)
        env.pop("S3DLIO_DIRECT_IO_UNALIGNED", None)
        env.pop("RUST_LOG", None)
        done = subprocess.run(
            [sys.executable, "-c", program], env=env, capture_output=True, text=True
        )
        assert done.returncode == 0, done.stderr
        said = (done.stdout + done.stderr).count("does not start on a page")
        assert said == 1, done.stdout + done.stderr


def test_upload_generated_objects_and_checkpoints_pass_under_error(tmp_path):
    """What s3dlio reads, generates and builds itself is never refused. In a process of its own,
    because a store reads the policy when it is made."""
    path = os.environ.get("S3DLIO_TEST_DIR", str(tmp_path))
    with tempfile.TemporaryDirectory(dir=path) as scratch:
        with open(os.path.join(scratch, "source.bin"), "wb") as f:
            f.write(b"q" * 5000)
        program = f"""
import s3dlio
base = 'direct://{scratch}'
s3dlio.upload(['{scratch}/source.bin'], base + '/up/')
for kind in ['zeros', 'npz', 'tfrecord', 'raw']:
    s3dlio.put(base + '/gen-' + kind + '/', 3, size=100001, object_type=kind)
    s3dlio.put(base + '/gen1-' + kind + '/', 1, size=7, object_type=kind)
data = s3dlio.aligned_buffer(10000)
for name, threshold in [('small', 1 << 30), ('large', 1)]:
    store = s3dlio.PyCheckpointStore(base + '/' + name, multipart_threshold=threshold)
    store.save(1, 1, 'test', data)
    assert bytes(store.load_latest()) == bytes(data)
"""
        env = dict(os.environ, S3DLIO_DIRECT_IO_UNALIGNED="error")
        done = subprocess.run(
            [sys.executable, "-c", program], env=env, capture_output=True, text=True
        )
        assert done.returncode == 0, done.stderr


def test_a_chosen_log_level_without_warnings_is_respected(tmp_path):
    """init_logging('error') asked for no warnings, so none is written to stderr either."""
    path = os.environ.get("S3DLIO_TEST_DIR", str(tmp_path))
    with tempfile.TemporaryDirectory(dir=path) as scratch:
        program = (
            "import s3dlio\n"
            "s3dlio.init_logging('error')\n"
            "view = memoryview(s3dlio.aligned_buffer(100001)).cast('B')[1:]\n"
            f"s3dlio.put_bytes('direct://{scratch}/a', view)\n"
        )
        env = dict(os.environ)
        env.pop("S3DLIO_DIRECT_IO_UNALIGNED", None)
        env.pop("RUST_LOG", None)
        done = subprocess.run(
            [sys.executable, "-c", program], env=env, capture_output=True, text=True
        )
        assert done.returncode == 0, done.stderr
        assert "does not start on a page" not in done.stdout + done.stderr
