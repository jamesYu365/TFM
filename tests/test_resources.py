from types import SimpleNamespace

import pytest

from tfm.data.prepare import hub_prepare
from tfm.io import recorded_hash, sha256, verify_receipt, write_json


def test_hub_wrapped_rate_limit_respects_backoff(monkeypatch):
    import requests
    from huggingface_hub.errors import LocalEntryNotFoundError

    from tfm.data.prepare import retry_network

    response = requests.Response()
    response.status_code = 429
    response.headers["Retry-After"] = "120"
    cause = requests.HTTPError("rate limited", response=response)
    wrapped = LocalEntryNotFoundError("missing locally after failed HEAD")
    wrapped.__cause__ = cause
    waits = []
    attempts = []
    monkeypatch.setattr("tfm.data.prepare.time.sleep", waits.append)

    def request():
        attempts.append(1)
        if len(attempts) == 1:
            raise wrapped
        return "ok"

    assert retry_network(request, "example") == "ok"
    assert len(attempts) == 2
    assert sum(waits) >= 120


def test_download_plan_does_not_download(monkeypatch, tmp_path):
    monkeypatch.setenv("TFM_MODEL_DIR", str(tmp_path))
    info = SimpleNamespace(
        sha="revision",
        siblings=[
            SimpleNamespace(rfilename="weights.ckpt", size=10),
            SimpleNamespace(rfilename="unwanted.bin", size=1000),
        ],
    )
    monkeypatch.setattr(
        "tfm.data.prepare.resources",
        lambda: {
            "models": {
                "example": {
                    "repo_id": "owner/model",
                    "revision": "revision",
                    "directory": "example",
                    "patterns": ["weights.ckpt"],
                }
            }
        },
    )
    monkeypatch.setattr(
        "tfm.data.prepare.HfApi", lambda: SimpleNamespace(repo_info=lambda *a, **k: info)
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("A download plan must not download files")

    monkeypatch.setattr("tfm.data.prepare.download_files", forbidden)
    hub_prepare("models", "example", [], execute=False)
    assert not (tmp_path / "example").exists()


def test_modified_resource_does_not_match_receipt(tmp_path):
    resource = tmp_path / "weights.ckpt"
    resource.write_bytes(b"original")
    spec = {"repo_id": "owner/model", "revision": "fixed"}
    write_json(
        tmp_path / "receipt-example.json",
        {
            **spec,
            "sha256": {resource.name: sha256(resource)},
        },
    )
    verify_receipt(tmp_path, resource.name, spec)
    resource.write_bytes(b"modified")
    with pytest.raises(ValueError, match="No matching pinned"):
        verify_receipt(tmp_path, resource.name, spec)


def test_runtime_provenance_does_not_read_checkpoint_bytes(monkeypatch, tmp_path):
    spec = {"repo_id": "owner/model", "revision": "pinned"}
    write_json(tmp_path / "receipt-example.json", {**spec, "sha256": {"weights.pt": "recorded"}})

    def forbidden(*args):
        raise AssertionError("Runtime must not rehash prepared resource contents")

    monkeypatch.setattr("tfm.io.sha256", forbidden)
    assert recorded_hash(tmp_path, "weights.pt", spec) == "recorded"
    assert recorded_hash(tmp_path, "weights.pt", {**spec, "revision": "other"}) is None


def test_interrupted_download_retries_before_writing_receipt(monkeypatch, tmp_path):
    import requests

    spec = {
        "repo_id": "owner/model",
        "revision": "fixed",
        "directory": "example",
        "patterns": ["weights.ckpt"],
    }
    info = SimpleNamespace(
        sha="fixed",
        siblings=[
            SimpleNamespace(rfilename="weights.ckpt", size=10),
        ],
    )
    monkeypatch.setenv("TFM_MODEL_DIR", str(tmp_path))
    monkeypatch.setattr("tfm.data.prepare.resources", lambda: {"models": {"example": spec}})
    monkeypatch.setattr(
        "tfm.data.prepare.HfApi", lambda: SimpleNamespace(repo_info=lambda *a, **k: info)
    )
    monkeypatch.setattr("tfm.data.prepare.time.sleep", lambda _: None)
    attempts = []

    def download(**kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            assert not list(tmp_path.glob("**/receipt-*.json"))
            raise requests.exceptions.ChunkedEncodingError("truncated")
        destination = kwargs["local_dir"]
        destination.mkdir(parents=True)
        (destination / "weights.ckpt").write_bytes(b"weights123")

    monkeypatch.setattr("tfm.data.prepare.download_files", download)
    hub_prepare("models", "example", [], execute=True)
    assert len(attempts) == 2
    verify_receipt(tmp_path / "example", "weights.ckpt", spec)
