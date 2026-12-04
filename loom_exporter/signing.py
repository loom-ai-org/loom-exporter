"""Signing an export, so the engine loads it under its default policy (loom.cpp ADR-148, ADR-149).

    loom-sign keygen NAME            writes NAME.key (secret, mode 0600) and NAME.pub (the line others trust)
    loom-sign sign NAME.key FILE...  writes FILE.sig beside each FILE
    loom-sign keyid NAME.pub|.key    prints the key's id
    loom-export CKPT -o model.gguf --sign-key NAME.key   signs as it exports (also $LOOM_SIGN_KEY)

The engine refuses an unsigned model by default. A signature is a detached `model.gguf.sig`: a DSSE envelope
whose payload is an in-toto Statement naming the file's SHA-256 and size, signed with Ed25519. Publish it
beside the model, and publish NAME.pub so people can trust it (`python -m loom trust add NAME.pub --scope
'hf://<you>/*'`, in loom-py).

**The same bytes as loom.cpp's `scripts/loom_sign.py`.** This is a copy of its signing half, so an export can
be signed without a loom.cpp checkout. `tests/ci/test_signing.py` pins a signature made by that script, byte
for byte, so the two cannot drift. Checking a signature is the engine's job (loading the file checks it), and
that script's `verify` does it in Python.

Requires: pip install cryptography (the `sign` extra).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import sys
from pathlib import Path

PAYLOAD_TYPE = "application/vnd.in-toto+json"
STATEMENT_TYPE = "https://in-toto.io/Statement/v1"
PREDICATE_TYPE = "https://github.com/loom-ai-org/loom.cpp/model-signature/v1"
SECRET_TAG = "ed25519-secret"
SIGNATURE_SUFFIX = ".sig"


def _crypto():
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey  # noqa: PLC0415
        from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat  # noqa: PLC0415
    except ImportError:
        raise ImportError("signing needs `cryptography`: pip install 'loom-exporter[sign]'") from None
    return Ed25519PrivateKey, Encoding, PublicFormat


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _raw_public(secret) -> bytes:
    _, Encoding, PublicFormat = _crypto()
    return secret.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)


def key_id(public: bytes) -> str:
    """The first 16 hex digits of the SHA-256 of the raw 32-byte public key, as the engine names a key."""
    return hashlib.sha256(public).hexdigest()[:16]


def _pae(payload: bytes) -> bytes:
    t = PAYLOAD_TYPE.encode()
    return b"DSSEv1 %d %s %d %s" % (len(t), t, len(payload), payload)


def _digest(path: Path) -> tuple[str, int]:
    h, size = hashlib.sha256(), 0
    with open(path, "rb") as f:
        while chunk := f.read(4 << 20):
            h.update(chunk)
            size += len(chunk)
    return h.hexdigest(), size


def load_key(path: str | os.PathLike):
    """A secret key written by `keygen` (here or by loom_sign.py). Raises ValueError for anything else."""
    Ed25519PrivateKey, _, _ = _crypto()
    path = Path(path).expanduser()
    tag, _, value = path.read_text().strip().partition(" ")
    if tag != SECRET_TAG:
        raise ValueError(f"{path}: not a loom secret key (expected '{SECRET_TAG} <base64 seed>'); a .pub is "
                         f"the public half, which cannot sign")
    return Ed25519PrivateKey.from_private_bytes(base64.b64decode(value.split()[0], validate=True))


def keygen(name: str | os.PathLike) -> tuple[Path, Path, str]:
    """Writes NAME.key (mode 0600, never overwritten) and NAME.pub. Returns both paths and the key id."""
    Ed25519PrivateKey, _, _ = _crypto()
    secret_path, public_path = Path(f"{name}.key"), Path(f"{name}.pub")
    secret = Ed25519PrivateKey.generate()
    fd = os.open(secret_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)  # FileExistsError: keep the old key
    with os.fdopen(fd, "w") as f:
        f.write(f"{SECRET_TAG} {_b64(secret.private_bytes_raw())}\n")
    public = _raw_public(secret)
    public_path.write_text(f"ed25519 {_b64(public)} {Path(name).name}\n")
    return secret_path, public_path, key_id(public)


def signature_for(path: Path, secret) -> dict:
    """The envelope for `path` as it is now: sign a file after its last change."""
    digest, size = _digest(path)
    statement = {
        "_type": STATEMENT_TYPE,
        "subject": [{"name": path.name, "digest": {"sha256": digest}}],
        "predicateType": PREDICATE_TYPE,
        "predicate": {"size": size},
    }
    payload = json.dumps(statement, separators=(",", ":"), sort_keys=True).encode()
    return {
        "payloadType": PAYLOAD_TYPE,
        "payload": _b64(payload),
        "signatures": [{"keyid": key_id(_raw_public(secret)), "sig": _b64(secret.sign(_pae(payload)))}],
    }


def sign_file(path: str | os.PathLike, secret) -> Path:
    """Writes `<path>.sig` beside `path`, which is where the engine looks for it. Returns its path."""
    path = Path(path)
    out = path.with_name(path.name + SIGNATURE_SUFFIX)
    out.write_text(json.dumps(signature_for(path, secret), indent=2) + "\n")
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="loom-sign", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("keygen", help="make a key pair").add_argument("name")
    s = sub.add_parser("sign", help="write FILE.sig beside each FILE")
    s.add_argument("key")
    s.add_argument("files", nargs="+")
    sub.add_parser("keyid", help="a key's id").add_argument("key")
    a = p.parse_args(argv)
    try:
        if a.cmd == "keygen":
            secret_path, public_path, kid = keygen(a.name)
            print(f"{secret_path}: the secret half. Keep it private and backed up; anyone with it can sign as you.")
            print(f"{public_path}: the public half (key id {kid}). Publish it beside your models.")
        elif a.cmd == "sign":
            secret = load_key(a.key)
            for f in a.files:
                print(sign_file(f, secret))
        else:
            text = Path(a.key).read_text()
            if text.startswith(SECRET_TAG):
                print(key_id(_raw_public(load_key(a.key))))
            else:
                for line in text.splitlines():
                    line = line.split("#", 1)[0].split()
                    if len(line) >= 2 and line[0] == "ed25519":
                        print(key_id(base64.b64decode(line[1], validate=True)))
    except (ValueError, FileExistsError, FileNotFoundError, ImportError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
