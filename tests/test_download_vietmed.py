import hashlib
import json

import pytest

from data import download_vietmed
from scripts.evaluation import ner_alignment


def test_ner_revision_matches_alignment():
    assert download_vietmed.NER_REVISION == ner_alignment.NER_REVISION


def test_download_ner_verifies_files_and_preserves_existing_manifest(tmp_path, monkeypatch):
    source = {"README.md": b"readme", "data/train.parquet": b"parquet"}
    expected = {name: (len(value), hashlib.sha256(value).hexdigest()) for name, value in source.items()}
    monkeypatch.setattr(download_vietmed, "NER_FILES", expected)
    calls = []

    def fake_download(*, filename, local_dir, **kwargs):
        calls.append(filename)
        path = __import__("pathlib").Path(local_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(source[filename])
        return str(path)

    monkeypatch.setattr(download_vietmed, "hf_hub_download", fake_download)
    result = download_vietmed.download_ner(tmp_path)
    manifest = json.loads((result / "download_manifest.json").read_text(encoding="utf8"))
    assert manifest["revision"] == download_vietmed.NER_REVISION
    assert set(manifest["files"]) == set(source)
    assert len(calls) == 2
    assert download_vietmed.download_ner(tmp_path) == result
    assert len(calls) == 2
    (result / "data/train.parquet").write_bytes(b"bad")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        download_vietmed.download_ner(tmp_path)
