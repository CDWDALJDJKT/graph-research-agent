"""Invoke the unmodified, separately obtained i-DeepSearch Qwen masking kernel.

The project does not redistribute this dependency. See docs/V3_MASK.md for
the source location, hash, version and differences from the paper protocol.
"""
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
from types import ModuleType


COMMIT = "d60fff4e7bcdea50ddccf8fc6e037e768ced65dd"
KERNEL = Path(
    os.environ.get(
        "IDEEPSEARCH_KERNEL",
        str(Path(__file__).resolve().parents[2] / "upstream/tools_context_management.py"),
    )
)
SHA256 = "b69aaa16e1d2e18831822da7736f4e63cccc715c494b8c1f93e3d4f0bd71e7b5"


@lru_cache(maxsize=1)
def load_kernel():
    """Load only verified bytes, without importing the upstream agent or any services."""
    source = KERNEL.read_bytes()
    if sha256(source).hexdigest() != SHA256:
        raise ValueError("unexpected observation-masking kernel, see docs/V3_MASK.md")
    kernel = ModuleType("ideepsearch.context_management")
    kernel.__file__ = str(KERNEL)
    exec(compile(source, str(KERNEL), "exec"), kernel.__dict__)
    return kernel._auto_archive_old_results
