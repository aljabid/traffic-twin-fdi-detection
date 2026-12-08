from __future__ import annotations

import time

import pytest

oqs = pytest.importorskip("oqs")

from smart_city_security.hardware.pq_session import (
    KEM,
    SIGNATURE,
    HandshakeError,
    handshake,
    session_key,
    transcript,
)


class Device:

    def __init__(self, signer_secret: bytes, tamper: str = "") -> None:
        self.secret, self.tamper = signer_secret, tamper
        self.out: list[bytes] = []
        self.node_key: bytes | None = None
        self.last_answer = b""

    def write(self, data: bytes) -> int:
        _, device, session, public_hex = data.decode().strip().split(",")
        public = bytes.fromhex(public_hex)
        with oqs.KeyEncapsulation(KEM) as kem, oqs.Signature(SIGNATURE, self.secret) as signer:
            ciphertext, secret = kem.encap_secret(public)
            signed = transcript(device, int(session), public, ciphertext)
            signature = signer.sign(signed)
        self.node_key = session_key(secret, signed)
        if self.tamper == "ciphertext":
            ciphertext = bytes([ciphertext[0] ^ 1]) + ciphertext[1:]
        answer = f"HS,{ciphertext.hex()},{signature.hex()},1500,90000\n".encode()
        if self.tamper == "replay" and self.last_answer:
            answer = self.last_answer
        self.last_answer = answer
        self.out = [b"# noise\n", answer]
        return len(data)

    def readline(self) -> bytes:
        return self.out.pop(0) if self.out else b""


@pytest.fixture(scope="module")
def keys() -> tuple[bytes, bytes]:
    with oqs.Signature(SIGNATURE) as signer:
        public = signer.generate_keypair()
        return public, signer.export_secret_key()


def test_both_sides_derive_the_same_key(keys: tuple[bytes, bytes]) -> None:
    device = Device(keys[1])
    done = handshake(device, "A1", 42, keys[0])
    assert done.key == device.node_key and len(done.key) == 16
    assert done.device_signing_ms == 90.0
    again = handshake(device, "A1", 43, keys[0])
    assert again.key != done.key


def test_wrong_device_key_is_refused(keys: tuple[bytes, bytes]) -> None:
    with oqs.Signature(SIGNATURE) as other:
        other.generate_keypair()
        impostor = Device(other.export_secret_key())
    with pytest.raises(HandshakeError, match="signature"):
        handshake(impostor, "A1", 42, keys[0])


def test_changed_ciphertext_is_refused(keys: tuple[bytes, bytes]) -> None:
    with pytest.raises(HandshakeError, match="signature"):
        handshake(Device(keys[1], tamper="ciphertext"), "A1", 42, keys[0])


def test_replayed_answer_is_refused(keys: tuple[bytes, bytes]) -> None:
    device = Device(keys[1], tamper="replay")
    handshake(device, "A1", 42, keys[0])
    with pytest.raises(HandshakeError, match="signature"):
        handshake(device, "A1", 43, keys[0])


def test_silence_times_out(keys: tuple[bytes, bytes]) -> None:
    class Silent:
        def write(self, data: bytes) -> int:
            return len(data)

        def readline(self) -> bytes:
            time.sleep(0.01)
            return b""

    with pytest.raises(HandshakeError, match="no answer"):
        handshake(Silent(), "A1", 1, keys[0], timeout_s=0.1)
