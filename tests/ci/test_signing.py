"""Signing an export (loom.cpp ADR-148): `loom_exporter.signing` and `loom-export --sign-key`.

The format is the engine's, and its reference writer is loom.cpp's `scripts/loom_sign.py`. This repo has no
loom.cpp checkout in CI, so the pin is a signature that script made: Ed25519 is deterministic, and the same key
over the same file must give the same bytes here, or the engine would refuse what this writes.
"""
import base64
import json
import os
import stat
import types

import pytest

pytest.importorskip("cryptography")
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey  # noqa: E402

from loom_exporter import main_export as main_export_module  # noqa: E402
from loom_exporter import signing  # noqa: E402

GOLDEN_FILE = b"loom golden file\n"
# loom.cpp scripts/loom_sign.py's signature_for(x.gguf, key from seed bytes(range(32))), json.dumps(indent=2)+"\n".
GOLDEN_SIG = """{
  "payloadType": "application/vnd.in-toto+json",
  "payload": "eyJfdHlwZSI6Imh0dHBzOi8vaW4tdG90by5pby9TdGF0ZW1lbnQvdjEiLCJwcmVkaWNhdGUiOnsic2l6ZSI6MTd9LCJwcmVkaWNhdGVUeXBlIjoiaHR0cHM6Ly9naXRodWIuY29tL2xvb20tYWktb3JnL2xvb20uY3BwL21vZGVsLXNpZ25hdHVyZS92MSIsInN1YmplY3QiOlt7ImRpZ2VzdCI6eyJzaGEyNTYiOiI3YThlOGQ5YjY1M2IwODU5ZWRlODY5NmQ0NjgxMTkyYzE2Yzc3MDA2MTZkY2U3MDkwYzg4M2RhNTAwMWU1NDMzIn0sIm5hbWUiOiJ4LmdndWYifV19",
  "signatures": [
    {
      "keyid": "56475aa75463474c",
      "sig": "+INgJXdxl1DYDjgFfPsYvbUfm3DOmQiGhf3qIGVvI6uMjZKV9+1KPD+ccK6UzHauy5QOT69hcGRdesUBvdc7AQ=="
    }
  ]
}
"""
GOLDEN_KEY = bytes(range(32))


def _secret_file(tmp_path, seed=GOLDEN_KEY):
    path = tmp_path / "me.key"
    path.write_text(f"ed25519-secret {base64.b64encode(seed).decode()}\n")
    return path


def test_a_signature_is_byte_identical_to_loom_sign_py(tmp_path):
    f = tmp_path / "x.gguf"
    f.write_bytes(GOLDEN_FILE)
    out = signing.sign_file(f, signing.load_key(_secret_file(tmp_path)))
    assert out == tmp_path / "x.gguf.sig"
    assert out.read_text() == GOLDEN_SIG


def test_the_signature_verifies_and_names_the_file(tmp_path):
    f = tmp_path / "m.gguf"
    f.write_bytes(os.urandom(1000))
    secret = signing.load_key(_secret_file(tmp_path, os.urandom(32)))
    envelope = json.loads(signing.sign_file(f, secret).read_text())
    payload = base64.b64decode(envelope["payload"])
    public = secret.public_key()
    public.verify(base64.b64decode(envelope["signatures"][0]["sig"]), signing._pae(payload))
    statement = json.loads(payload)
    assert statement["subject"][0]["digest"]["sha256"] == signing._digest(f)[0]
    assert statement["predicate"]["size"] == 1000


def test_keygen_writes_a_private_key_and_never_overwrites_one(tmp_path):
    secret_path, public_path, kid = signing.keygen(tmp_path / "acme")
    assert stat.S_IMODE(secret_path.stat().st_mode) == 0o600
    kind, b64, name = public_path.read_text().split()
    assert (kind, name) == ("ed25519", "acme") and kid == signing.key_id(base64.b64decode(b64))
    Ed25519PublicKey.from_public_bytes(base64.b64decode(b64))
    assert signing.key_id(signing._raw_public(signing.load_key(secret_path))) == kid
    before = secret_path.read_text()
    with pytest.raises(FileExistsError):
        signing.keygen(tmp_path / "acme")
    assert secret_path.read_text() == before


def test_a_public_key_is_not_a_signing_key(tmp_path):
    _, public_path, _ = signing.keygen(tmp_path / "acme")
    with pytest.raises(ValueError, match="public half"):
        signing.load_key(public_path)


def test_the_cli(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert signing.main(["keygen", "acme"]) == 0
    (tmp_path / "a.gguf").write_bytes(b"a")
    assert signing.main(["sign", "acme.key", "a.gguf"]) == 0
    assert (tmp_path / "a.gguf.sig").is_file()
    assert signing.main(["keyid", "acme.pub"]) == 0 and signing.main(["keyid", "acme.key"]) == 0
    out = capsys.readouterr().out.split()
    assert out[-1] == out[-2]
    assert signing.main(["keygen", "acme"]) == 1  # exists: an error, not an overwrite


def _fake_export(monkeypatch, written):
    """`main_export` with a registry whose one recognizer writes `written` bytes to the output path."""
    def build_config(path, output_path):
        def export():
            with open(output_path, "wb") as f:
                f.write(written)
            return output_path
        return types.SimpleNamespace(export=export, companions=lambda: [])

    recognizer = types.SimpleNamespace(task="text-to-speech", build_config=build_config)
    registry = types.SimpleNamespace(detect=lambda path, task: recognizer, get=lambda task, model: recognizer)
    monkeypatch.setattr(main_export_module, "default_registry", lambda: registry)


def test_export_signs_the_file_it_wrote(tmp_path, monkeypatch):
    _fake_export(monkeypatch, GOLDEN_FILE)
    out = tmp_path / "x.gguf"
    main_export_module.main_export(str(tmp_path), str(out), sign_key=str(_secret_file(tmp_path)))
    assert (tmp_path / "x.gguf.sig").read_text() == GOLDEN_SIG


def test_export_takes_the_key_from_the_environment(tmp_path, monkeypatch):
    _fake_export(monkeypatch, GOLDEN_FILE)
    monkeypatch.setenv("LOOM_SIGN_KEY", str(_secret_file(tmp_path)))
    main_export_module.main_export(str(tmp_path), str(tmp_path / "x.gguf"))
    assert (tmp_path / "x.gguf.sig").read_text() == GOLDEN_SIG


def test_a_bad_key_fails_before_the_export(tmp_path, monkeypatch):
    _fake_export(monkeypatch, b"never written")
    monkeypatch.delenv("LOOM_SIGN_KEY", raising=False)
    with pytest.raises(FileNotFoundError):
        main_export_module.main_export(str(tmp_path), str(tmp_path / "x.gguf"), sign_key=str(tmp_path / "missing.key"))
    assert not (tmp_path / "x.gguf").exists()


def test_no_key_no_signature(tmp_path, monkeypatch):
    _fake_export(monkeypatch, b"x")
    monkeypatch.delenv("LOOM_SIGN_KEY", raising=False)
    main_export_module.main_export(str(tmp_path), str(tmp_path / "x.gguf"))
    assert not (tmp_path / "x.gguf.sig").exists()
