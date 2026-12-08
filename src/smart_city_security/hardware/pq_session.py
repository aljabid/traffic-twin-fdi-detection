from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

KEM = "ML-KEM-768"
SIGNATURE = "ML-DSA-65"
KEY_BYTES = 16


class Port(Protocol):
    def write(self, data: bytes) -> int | None: ...

    def readline(self) -> bytes: ...


def _oqs() -> Any:
    import oqs

    return oqs


def transcript(device: str, session: int, public_key: bytes, ciphertext: bytes) -> bytes:
    return (b"SCS-PQ1" + device.encode("ascii") + b"," + str(session).encode("ascii")
            + hashlib.sha256(public_key).digest() + hashlib.sha256(ciphertext).digest())


def session_key(secret: bytes, signed: bytes) -> bytes:
    return hashlib.sha256(b"SCS-K1" + secret + hashlib.sha256(signed).digest()).digest()[:KEY_BYTES]


@dataclass(frozen=True, slots=True)
class Established:
    device: str
    session: int
    key: bytes
    device_encapsulation_ms: float
    device_signing_ms: float
    host_ms: float
    total_ms: float


class HandshakeError(Exception):
    pass


def handshake(port: Port, device: str, session: int, device_public_key: bytes, timeout_s: float = 10.0) -> Established:
    oqs = _oqs()
    started = time.perf_counter()
    with oqs.KeyEncapsulation(KEM) as kem, oqs.Signature(SIGNATURE) as verifier:
        host_start = time.perf_counter()
        public_key = kem.generate_keypair()
        host_ms = (time.perf_counter() - host_start) * 1000.0
        port.write(f"H,{device},{session},{public_key.hex()}\n".encode("ascii"))
        deadline = time.monotonic() + timeout_s
        reply = ""
        while time.monotonic() < deadline:
            line = port.readline().decode("ascii", errors="ignore").strip()
            if line.startswith(("HS,", "ERR")):
                reply = line
                break
        if not reply.startswith("HS,"):
            raise HandshakeError(reply or "no answer from the device")
        try:
            _, ciphertext_hex, signature_hex, encapsulation_us, signing_us = reply.split(",")
            ciphertext, signature = bytes.fromhex(ciphertext_hex), bytes.fromhex(signature_hex)
        except ValueError as error:
            raise HandshakeError("malformed answer") from error
        host_start = time.perf_counter()
        signed = transcript(device, session, public_key, ciphertext)
        if not verifier.verify(signed, signature, device_public_key):
            raise HandshakeError("signature does not verify")
        key = session_key(kem.decap_secret(ciphertext), signed)
        host_ms += (time.perf_counter() - host_start) * 1000.0
    return Established(device, session, key, int(encapsulation_us) / 1000.0, int(signing_us) / 1000.0,
                       host_ms, (time.perf_counter() - started) * 1000.0)


def provision(port: Port, timeout_s: float = 30.0) -> bytes:
    port.write(b"P\n")
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        line = port.readline().decode("ascii", errors="ignore").strip()
        if line.startswith("PK,"):
            return bytes.fromhex(line[3:])
    raise HandshakeError("no public key from the device")


def open_port(name: str) -> Any:
    import serial

    port = serial.Serial(name, 115200, timeout=0.5)
    time.sleep(2.5)
    port.reset_input_buffer()
    return port


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    first = sub.add_parser("provision", help="read the ESP32's ML-DSA-65 public key and register it")
    first.add_argument("--port", required=True)
    first.add_argument("--device", default="A1")
    first.add_argument("--registry", type=Path, default=Path("configs/bench_node_pq.json"))
    test = sub.add_parser("test", help="run handshakes without a node and print their times")
    test.add_argument("--port", required=True)
    test.add_argument("--device", default="A1")
    test.add_argument("--registry", type=Path, default=Path("configs/bench_node_pq.json"))
    test.add_argument("--runs", type=int, default=20)
    args = parser.parse_args(argv)
    port = open_port(args.port)
    if args.command == "provision":
        registry = json.loads(args.registry.read_text(encoding="utf-8")) if args.registry.exists() else {}
        registry[args.device] = provision(port).hex()
        args.registry.write_text(json.dumps(registry, indent=1) + "\n", encoding="utf-8")
        print(f"registered {args.device} in {args.registry}")
        return 0
    public = bytes.fromhex(json.loads(args.registry.read_text(encoding="utf-8"))[args.device])
    for i in range(args.runs):
        done = handshake(port, args.device, int(time.time()) + i, public)
        print(json.dumps({"encapsulation_ms": done.device_encapsulation_ms, "signing_ms": done.device_signing_ms,
                          "host_ms": round(done.host_ms, 2), "total_ms": round(done.total_ms, 1)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
