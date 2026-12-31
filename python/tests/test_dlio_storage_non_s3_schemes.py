"""The DLIO storage integrations with URIs that are not ``s3://``.

``MultipartUploadWriter`` takes ``s3://`` URIs only, but both integrations handed it every object
from the multipart threshold on, so a large object on ``file://``, ``direct://``, ``az://`` or
``gs://`` failed with "URI must start with s3://".

``file://`` stands for all of them here: it takes the same path and needs no server.
``dlio_benchmark`` is not a dependency of this repo; its import surface is faked the same way as
in ``test_s3dlio_storage_multipart_write_failure.py``.
"""

import io
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_s3dlio_storage_multipart_write_failure import (
    ENV_VARS,
    _install_fake_dlio_benchmark,
)

_install_fake_dlio_benchmark()

import s3dlio
from s3dlio.integrations.dlio import s3_torch_storage, s3dlio_storage

MIB = 1024 * 1024
STORAGES = [
    pytest.param(s3dlio_storage.S3dlioStorage, id="s3dlio_storage"),
    pytest.param(s3_torch_storage.S3PyTorchConnectorStorage, id="s3_torch_storage"),
]


@pytest.fixture(autouse=True)
def _multipart_env(monkeypatch):
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("S3DLIO_MULTIPART_THRESHOLD_MB", "1")


def _storage(cls, prefix):
    store = object.__new__(cls)
    store.prefix = prefix
    return store


@pytest.mark.parametrize("storage_cls", STORAGES)
def test_a_large_object_reaches_a_backend_without_multipart(tmp_path, storage_cls):
    payload = os.urandom(3 * MIB)
    store = _storage(storage_cls, f"file://{tmp_path}")
    store.put_data(f"file://{tmp_path}/big.npz", io.BytesIO(payload))
    assert (tmp_path / "big.npz").read_bytes() == payload


@pytest.mark.parametrize("storage_cls", STORAGES)
@pytest.mark.parametrize("scheme", ["az", "gs", "direct"])
def test_the_put_gets_the_memory_of_the_caller(monkeypatch, storage_cls, scheme):
    """Zero copy: what ``put_bytes`` receives is the ``BytesIO``'s own memory."""
    source = io.BytesIO(bytes(2 * MIB))
    calls = []

    def put_bytes(uri, data):
        with source.getbuffer() as own:
            own[5] = 77  # seen through `data` only if it is the same memory
        calls.append((uri, len(data), data[5]))

    monkeypatch.setattr(s3dlio, "put_bytes", put_bytes)
    uri = f"{scheme}://tank/train/big.npz"
    _storage(storage_cls, f"{scheme}://tank/train").put_data(uri, source)
    assert calls == [(uri, 2 * MIB, 77)]


@pytest.mark.parametrize("storage_cls", STORAGES)
def test_a_large_s3_object_is_still_a_multipart_upload(monkeypatch, storage_cls):
    class Refused(Exception):
        pass

    def from_uri(uri, **options):
        raise Refused(uri)

    monkeypatch.setattr(
        s3dlio.MultipartUploadWriter, "from_uri", staticmethod(from_uri)
    )
    with pytest.raises(Refused, match="s3://bucket/big.npz"):
        _storage(storage_cls, "s3://bucket").put_data(
            "s3://bucket/big.npz", io.BytesIO(bytes(2 * MIB))
        )
