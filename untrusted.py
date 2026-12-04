"""Safe reading and checks for prediction files downloaded from other competitors.

Those files are untrusted. They are parsed here without pickle, and each array header is checked
against the real data size before any memory is allocated, so a malformed or hostile file is
rejected with UntrustedFileError instead of crashing, unpickling code or exhausting memory.
"""

import io
import math
import os
import tokenize
import zipfile

import numpy as np
from numpy.lib import format as npf
from scipy.stats import spearmanr

MAX_BYTES = 1 << 30  # 1 GiB: far above the largest real file (about 185 MB)
NUMERIC_KINDS = "biuf"  # bool, signed and unsigned integers, floats


class UntrustedFileError(ValueError):
    """The file is not a plain numeric .npy array of the size its header claims."""


class NotNumericError(UntrustedFileError):
    """A well-formed header, but for text, object or record data rather than numbers."""


def read_npy(data: bytes) -> np.ndarray:
    """Parse the bytes of a .npy file into a float64 array, or raise UntrustedFileError."""
    if len(data) > MAX_BYTES:
        raise UntrustedFileError(f"file is larger than {MAX_BYTES} bytes")
    fp = io.BytesIO(data)
    try:
        version = npf.read_magic(fp)
        if version == (1, 0):
            shape, fortran, dtype = npf.read_array_header_1_0(fp)
        elif version == (2, 0):
            shape, fortran, dtype = npf.read_array_header_2_0(fp)
        else:
            raise UntrustedFileError(f"unsupported .npy version {version}")
    except UntrustedFileError:
        raise
    except (ValueError, TypeError, SyntaxError, OverflowError, tokenize.TokenError) as e:
        raise UntrustedFileError(f"bad .npy header: {e}") from e
    if dtype.hasobject or dtype.kind not in NUMERIC_KINDS or dtype.fields is not None:
        raise NotNumericError(f"not a plain numeric dtype: {dtype}")
    if any(d < 0 for d in shape):
        raise UntrustedFileError(f"negative dimension in shape {shape}")
    count = math.prod(shape)
    offset = fp.tell()
    if count * dtype.itemsize != len(data) - offset:
        raise UntrustedFileError(f"header shape {shape} does not match the data size")
    arr = np.frombuffer(data, dtype=dtype, count=count, offset=offset)
    return arr.reshape(shape, order="F" if fortran else "C").astype(np.float64)


def load_npy(path: str) -> np.ndarray:
    """Read a .npy file from disk through read_npy."""
    if os.path.getsize(path) > MAX_BYTES:
        raise UntrustedFileError(f"{path} is larger than {MAX_BYTES} bytes")
    with open(path, "rb") as fh:
        return read_npy(fh.read())


def load_npz(path: str) -> dict[str, np.ndarray]:
    """Read the numeric .npy members of a .npz archive through read_npy, keyed by name without .npy.

    Members holding text or other non-numeric data (such as a list of names) are left out.
    """
    out = {}
    with zipfile.ZipFile(path) as zf:
        for info in zf.infolist():
            if not info.filename.endswith(".npy"):
                continue
            with zf.open(info) as fh:
                data = fh.read(MAX_BYTES + 1)  # bounded read, whatever the archive claims
            try:
                out[info.filename[: -len(".npy")]] = read_npy(data)
            except NotNumericError:
                continue
    return out


def skip_reason(oof: np.ndarray, test: np.ndarray, ref_test: np.ndarray, ntr: int, nte: int) -> str | None:
    """Why an out-of-fold / test prediction pair must be dropped from the stack, or None to keep it."""
    if len(oof) != ntr or len(test) != nte:
        return f"shape {len(oof)},{len(test)}"
    if not (np.isfinite(oof).all() and np.isfinite(test).all()):
        return "non-finite"
    if len(test) < 2 or np.ptp(test) == 0:
        return "constant test predictions"
    rho = spearmanr(test, ref_test).statistic
    if not rho >= 0.5:  # also catches NaN
        return f"test order? rho={rho:.2f}"
    return None
