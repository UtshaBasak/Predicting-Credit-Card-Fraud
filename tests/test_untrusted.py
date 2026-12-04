"""Tests for untrusted.py on small synthetic arrays (no competition data needed)."""

import io
import zipfile

import numpy as np
import pytest

from untrusted import UntrustedFileError, load_npz, read_npy, skip_reason


def npy_bytes(arr: np.ndarray, allow_pickle: bool = False) -> bytes:
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=allow_pickle)
    return buf.getvalue()


@pytest.mark.parametrize("dtype", ["<f8", ">f4", "<i8", "u1", "?"])
def test_read_npy_round_trips_numeric_arrays(dtype):
    arr = np.arange(12).reshape(3, 4).astype(dtype)
    out = read_npy(npy_bytes(arr))
    assert out.dtype == np.float64
    np.testing.assert_array_equal(out, arr.astype(np.float64))


def test_read_npy_keeps_fortran_order():
    arr = np.asfortranarray(np.arange(6, dtype=float).reshape(2, 3))
    np.testing.assert_array_equal(read_npy(npy_bytes(arr)), arr)


def test_read_npy_rejects_pickled_objects():
    with pytest.raises(UntrustedFileError):
        read_npy(npy_bytes(np.array([{"a": 1}], dtype=object), allow_pickle=True))


def test_read_npy_rejects_text_and_records():
    with pytest.raises(UntrustedFileError):
        read_npy(npy_bytes(np.array(["a", "b"])))
    with pytest.raises(UntrustedFileError):
        read_npy(npy_bytes(np.zeros(2, dtype=[("x", "f8")])))


@pytest.mark.parametrize("cut", [0, 5, 20, -1])
def test_read_npy_rejects_truncated_files(cut):
    data = npy_bytes(np.arange(10.0))
    with pytest.raises(UntrustedFileError):
        read_npy(data[:cut])


def test_read_npy_rejects_header_claiming_more_data_than_present():
    data = npy_bytes(np.arange(10.0)).replace(b"'shape': (10,)", b"'shape': (99999,)")
    with pytest.raises(UntrustedFileError):
        read_npy(data)


def test_read_npy_rejects_a_malformed_header():
    # Cutting the shape tuple short once leaked tokenize.TokenError out of numpy's header parser.
    data = npy_bytes(np.arange(10.0)).replace(b"(10,)", b"(1000", 1)
    with pytest.raises(UntrustedFileError):
        read_npy(data)


def test_read_npy_rejects_negative_dimensions():
    data = npy_bytes(np.arange(8.0).reshape(2, 4)).replace(b"'shape': (2, 4)", b"'shape': (-2, -4)")
    with pytest.raises(UntrustedFileError):
        read_npy(data)


def test_read_npy_rejects_non_npy_bytes():
    with pytest.raises(UntrustedFileError):
        read_npy(b"PK\x03\x04 not an npy file")


def test_load_npz_skips_text_members(tmp_path):
    path = tmp_path / "bundle.npz"
    np.savez(path, oof_a=np.arange(3.0), names=np.array(["a", "b", "c"]))
    out = load_npz(str(path))
    assert list(out) == ["oof_a"]
    np.testing.assert_array_equal(out["oof_a"], np.arange(3.0))


def test_load_npz_rejects_a_broken_member(tmp_path):
    path = tmp_path / "bundle.npz"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("oof_a.npy", npy_bytes(np.arange(10.0))[:-8])
    with pytest.raises(UntrustedFileError):
        load_npz(str(path))


RNG = np.random.default_rng(0)
REF = RNG.random(50)


def test_skip_reason_keeps_a_good_pair():
    assert skip_reason(RNG.random(40), REF + 0.01 * RNG.random(50), REF, 40, 50) is None


@pytest.mark.parametrize(
    ("oof", "test", "expected"),
    [
        (np.zeros(39), REF, "shape"),
        (np.full(40, np.nan), REF, "non-finite"),
        (np.zeros(40), np.where(np.arange(50) == 3, np.inf, REF), "non-finite"),
        (np.zeros(40), np.full(50, 0.5), "constant"),
        (np.zeros(40), -REF, "test order"),
    ],
)
def test_skip_reason_drops_bad_pairs(oof, test, expected):
    reason = skip_reason(oof, test, REF, 40, 50)
    assert reason is not None
    assert expected in reason
