import json
import struct

import numpy as np
import pytest

from usmith.models.qwen3 import read_safetensors


def test_read_safetensors_bf16_and_int(tmp_path):
    ml_dtypes = pytest.importorskip("ml_dtypes")
    a = np.arange(6, dtype=np.float32).reshape(2, 3).astype(ml_dtypes.bfloat16)
    b = np.array([1, 2], np.int32)
    hdr = json.dumps({"a": {"dtype": "BF16", "shape": [2, 3], "data_offsets": [0, 12]},
                      "b": {"dtype": "I32", "shape": [2], "data_offsets": [12, 20]},
                      "__metadata__": {"format": "pt"}}).encode()
    f = tmp_path / "m.safetensors"
    f.write_bytes(struct.pack("<Q", len(hdr)) + hdr + a.tobytes() + b.tobytes())
    d = read_safetensors(f)
    assert set(d) == {"a", "b"}
    np.testing.assert_array_equal(d["a"].astype(np.float32), np.arange(6).reshape(2, 3))
    np.testing.assert_array_equal(d["b"], b)
