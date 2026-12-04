"""Atheris fuzz target for untrusted.py: random bytes must either parse into a float64 array or be
rejected with UntrustedFileError, never crash, unpickle or allocate more than the input size.

Linux only (atheris has no Windows wheels). Run from the repository root:
    PYTHONPATH=. uv run python fuzz/fuzz_untrusted.py -max_total_time=60
"""

import sys

import atheris

with atheris.instrument_imports():
    import numpy as np

    from untrusted import UntrustedFileError, read_npy, skip_reason


def TestOneInput(data: bytes) -> None:  # atheris calls this name
    try:
        arr = read_npy(data)
    except UntrustedFileError:
        return
    assert arr.dtype == np.float64
    assert arr.nbytes <= 8 * len(data)  # never larger than the input could describe
    flat = arr.ravel()
    skip_reason(flat, flat, flat, len(flat), len(flat))  # must not raise on any parsed array


if __name__ == "__main__":
    atheris.Setup(sys.argv, TestOneInput)
    atheris.Fuzz()
