import io

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import soundfile as sf

from scripts.vimd_duration_audit import audit_shard


def wav(seconds):
    stream = io.BytesIO()
    sf.write(stream, np.zeros(int(seconds * 100), dtype=np.float32), 100, format="WAV")
    return stream.getvalue()


def test_strict_30_second_boundary_and_missing_audio(tmp_path):
    path = tmp_path / "test.parquet"
    data = [{"bytes": wav(30), "path": None},
            {"bytes": wav(30.01), "path": None},
            {"bytes": None, "path": None}]
    pq.write_table(pa.table({"audio": data}), path)
    counts, maximum = audit_shard(path)
    assert counts["rows"] == 3
    assert counts["over_30_seconds"] == 1
    assert counts["missing_duration"] == 1
    assert maximum == 30.01
