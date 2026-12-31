"""Issue #312: every buffer s3dlio allocates to hold object data starts on a page.

Run with the built wheel: python -m pytest tests/test_page_aligned_312.py
"""

import asyncio
import gc
import io
import os
import subprocess
import sys

import numpy as np
import pytest

import s3dlio

PAGE = os.sysconf("SC_PAGE_SIZE")
SIZES = [1, 4095, 4096, 4097, 4193, 64 * 1024, (1 << 20) + 1, 33 << 20]
ALIVE = 4
MIB = 1 << 20


def address(obj):
    return np.frombuffer(obj, dtype=np.uint8).ctypes.data


def on_page(obj, what):
    assert address(obj) % PAGE == 0, f"{what}: {memoryview(obj).nbytes} bytes not on a page"


@pytest.mark.parametrize("size", SIZES)
def test_generated_data(size):
    held = [s3dlio.generate_data(size) for _ in range(ALIVE)]
    held += [s3dlio.generate_data_with_threads(size, threads=2) for _ in range(ALIVE)]
    for data in held:
        assert memoryview(data).nbytes == size
        on_page(data, "generate_data")
    if size >= 4096:
        assert len(set(bytes(memoryview(d)) for d in held)) == len(held)


@pytest.mark.parametrize("size", SIZES)
def test_generate_npz_bytes(size):
    held = [s3dlio.generate_npz_bytes([size], "|u1", 2) for _ in range(ALIVE)]
    for data in held:
        on_page(data, "generate_npz_bytes")
    with io.BytesIO(bytes(memoryview(held[0]))) as f, np.load(f) as z:
        assert z["x"].shape == (size,)
        assert (z["y"] == 0).all()


@pytest.mark.parametrize("size", SIZES)
def test_gets_of_files(tmp_path, size):
    want = os.urandom(size)
    path = tmp_path / "obj"
    path.write_bytes(want)
    uri = f"file://{path}"
    held = [s3dlio.get(uri) for _ in range(ALIVE)]
    held += [data for _, data in s3dlio.get_many([uri] * ALIVE)]
    for data in held:
        assert bytes(memoryview(data)) == want
        on_page(data, "get / get_many")
    part = s3dlio.get_range(uri, size // 3, None)
    assert bytes(memoryview(part)) == want[size // 3 :]
    on_page(part, "get_range")


# `read_npz` reads from S3 only: a server that answers every GET with one file.
NPZ_SERVER = """
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
BODY = open(sys.argv[1], "rb").read()

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *args):
        pass
    def reply(self, body):
        self.send_response(200)
        self.send_header("Content-Length", str(len(BODY)))
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        self.reply(BODY)
    def do_HEAD(self):
        self.reply(b"")

server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
print("PORT", server.server_address[1], flush=True)
server.serve_forever()
"""

NPZ_SCENARIO = """
import gc, os, numpy as np, s3dlio
got = s3dlio.read_npz("s3://bucket/a.npz", "a")
assert got.ctypes.data % os.sysconf("SC_PAGE_SIZE") == 0, "not on a page"
want = np.arange(200_000, dtype=np.float32).reshape(1000, 200)
gc.collect()
assert got.flags.writeable and (got == want).all()
got += 1
assert got[999, 199] == 200_000
"""


def s3_env(port):
    return dict(
        os.environ,
        AWS_ENDPOINT_URL=f"http://127.0.0.1:{port}",
        AWS_ACCESS_KEY_ID="test",
        AWS_SECRET_ACCESS_KEY="test",
        AWS_REGION="us-east-1",
        AWS_EC2_METADATA_DISABLED="true",
        S3DLIO_LOAD_DOTENV="0",
    )


def against_server(command, scenario):
    server = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
    try:
        port = int(server.stdout.readline().split()[1])
        out = subprocess.run(
            [sys.executable, "-c", scenario],
            env=s3_env(port),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert out.returncode == 0, out.stderr[-3000:]
    finally:
        server.terminate()


def test_read_npz(tmp_path):
    path = tmp_path / "a.npz"
    np.savez(path, a=np.arange(200_000, dtype=np.float32).reshape(1000, 200))
    against_server([sys.executable, "-I", "-c", NPZ_SERVER, str(path)], NPZ_SCENARIO)


def load_all(uri):
    async def load():
        return [item async for item in s3dlio.create_async_loader(uri)]

    batches = asyncio.run(load())
    return [x for b in batches for x in (b if isinstance(b, list) else [b])]


def test_dataset_items(tmp_path):
    sizes = [4193, (1 << 20) + 1]
    for i, size in enumerate(sizes):
        (tmp_path / f"f{i}").write_bytes(bytes([i + 1]) * size)
    uri = f"file://{tmp_path}/"
    dataset = s3dlio.create_dataset(uri)

    async def get_items():
        return [await dataset.get_item(i) for i in range(len(sizes))]

    items = asyncio.run(get_items())
    items += load_all(uri)
    assert sorted(memoryview(x).nbytes for x in items) == sorted(sizes * 2)
    for item in items:
        on_page(item, "dataset item")


# The S3 stand-in answers every GET with the 4 bytes "mock". The client is process-global and
# latches its endpoint, so it runs in a fresh interpreter.
S3_SCENARIO = """
import asyncio, os, numpy as np, s3dlio
page = os.sysconf("SC_PAGE_SIZE")
held = [s3dlio.get("s3://bucket/key") for _ in range(8)]
held += [s3dlio.get_range("s3://bucket/key", 0, 4) for _ in range(8)]
held += [data for _, data in s3dlio.get_many(["s3://bucket/key"] * 8)]
dataset = s3dlio.create_dataset("s3://bucket/dir/")
async def load():
    held.append(await dataset.get_item(0))
    return [x async for x in s3dlio.create_async_loader("s3://bucket/dir/")]
for batch in asyncio.run(load()):
    held += batch if isinstance(batch, list) else [batch]
for data in held:
    address = np.frombuffer(data, dtype=np.uint8).ctypes.data
    assert bytes(memoryview(data)) == b"mock", bytes(memoryview(data))
    assert address % page == 0, address % page
print("OK", len(held))
"""


def test_gets_from_the_s3_stand_in():
    here = os.path.dirname(os.path.abspath(__file__))
    server = [sys.executable, "-I", os.path.join(here, "slow_s3_server.py"), "0"]
    against_server(server, S3_SCENARIO)


@pytest.mark.parametrize("size", [0, 1, 4193, (1 << 20) + 1])
def test_aligned_buffer(size):
    buf = s3dlio.aligned_buffer(size)
    view = memoryview(buf)
    assert view.nbytes == size and not view.readonly
    assert bytes(view) == b"\0" * size
    if size:
        on_page(buf, "aligned_buffer")
        del buf
        gc.collect()
        view[0] = 7  # the view keeps the memory alive
        view[size - 1] = 9
        assert view[size - 1] == 9


def test_aligned_buffer_absurd_size():
    with pytest.raises((MemoryError, OverflowError)):
        s3dlio.aligned_buffer(2**62)
    with pytest.raises(OverflowError):
        s3dlio.aligned_buffer(-1)


def test_generate_into_buffer_aligned(tmp_path):
    for size in SIZES:
        buf = s3dlio.aligned_buffer(size)
        assert s3dlio.generate_into_buffer(buf) == size
        if size >= 4096:
            assert len(set(bytes(memoryview(buf)[:4096]))) > 100


@pytest.mark.parametrize("offset", [0, 1, 13, 4095])
@pytest.mark.parametrize("size", [1, 511, 4193, (1 << 20) + 3, (33 << 20) + 5])
def test_generate_into_buffer_stays_inside(offset, size):
    guard = 64
    whole = bytearray(b"\xaa") * (offset + size + 2 * guard)
    target = memoryview(whole)[guard + offset : guard + offset + size]
    assert s3dlio.generate_into_buffer(target) == size
    assert whole[: guard + offset] == b"\xaa" * (guard + offset)
    assert whole[guard + offset + size :] == b"\xaa" * guard
    if size >= 511:
        assert bytes(target[:511]) != b"\xaa" * 511
        assert bytes(target[-511:]) != b"\xaa" * 511


def test_generate_into_buffer_into_numpy_and_dedup_compress():
    out = np.zeros(8 * MIB, dtype=np.uint8)
    assert s3dlio.generate_into_buffer(out, dedup=1, compress=4, threads=1) == out.size
    zeros = int((out == 0).sum())
    assert zeros > out.size // 2


def test_generate_into_buffer_reports_unaligned_once():
    code = """
import threading, s3dlio
s3dlio.init_logging("warn")
for _ in range(50):
    s3dlio.generate_into_buffer(s3dlio.aligned_buffer(8192))
print("ALIGNED-DONE", flush=True)
big = bytearray(3 * 8192)
view = memoryview(big)
base = __import__("numpy").frombuffer(big, dtype="uint8").ctypes.data
off = (-base) % 4096 + 1
def go():
    for _ in range(50):
        s3dlio.generate_into_buffer(view[off:off + 100])
threads = [threading.Thread(target=go) for _ in range(8)]
[t.start() for t in threads]
[t.join() for t in threads]
"""
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=60
    )
    text = out.stdout + out.stderr
    assert text.count("does not start on a page") == 1, text
    assert "s3dlio.aligned_buffer" in text


def peak_growth_kib(action):
    """How far the process's peak resident size rises above its current size in `action`."""
    with open("/proc/self/clear_refs", "w") as f:
        f.write("5")

    def read(key):
        with open("/proc/self/status") as f:
            return next(int(l.split()[1]) for l in f if l.startswith(key))

    before = read("VmRSS")
    action()
    return read("VmHWM") - before


def test_generate_into_buffer_takes_no_second_buffer():
    size = 512 * MIB
    out = np.ones(size, dtype=np.uint8)  # resident before the measurement
    s3dlio.generate_into_buffer(np.ones(64 * MIB, dtype=np.uint8))  # thread pools
    grown = peak_growth_kib(lambda: s3dlio.generate_into_buffer(out))
    assert grown < size // 1024 // 4, f"{grown} KiB more while filling {size // MIB} MiB"


def test_writable_torch_copy_is_aligned():
    torch_mod = pytest.importorskip("s3dlio.torch")
    buf = torch_mod._aligned_copy(b"y" * 4193)
    on_page(buf, "writable copy")
    assert bytes(memoryview(buf)) == b"y" * 4193


@pytest.mark.parametrize("size", [4193, (1 << 20) + 1])
def test_aligned_buffer_round_trips_through_direct(tmp_path, size):
    buf = s3dlio.aligned_buffer(size)
    s3dlio.generate_into_buffer(buf)
    uri = f"direct://{tmp_path}/obj"
    s3dlio.put_bytes(uri, buf)
    assert bytes(memoryview(s3dlio.get(f"file://{tmp_path}/obj"))) == bytes(memoryview(buf))
    got = s3dlio.get(uri)
    assert bytes(memoryview(got)) == bytes(memoryview(buf))
    on_page(got, "get direct://")
