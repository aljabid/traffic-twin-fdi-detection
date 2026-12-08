from __future__ import annotations

import hmac

MASK = (1 << 64) - 1
IV = 0x00001000808C0001
CONSTANTS = (0xF0, 0xE1, 0xD2, 0xC3, 0xB4, 0xA5, 0x96, 0x87, 0x78, 0x69, 0x5A, 0x4B)
RATE = 16
KEY_BYTES = NONCE_BYTES = TAG_BYTES = 16


def _ror(x: int, n: int) -> int:
    return ((x >> n) | (x << (64 - n))) & MASK


def _permute(s: list[int], rounds: int) -> None:
    for c in CONSTANTS[12 - rounds:]:
        x0, x1, x2, x3, x4 = s
        x2 ^= c
        x0 ^= x4
        x4 ^= x3
        x2 ^= x1
        t0, t1, t2, t3, t4 = (~x0 & x1, ~x1 & x2, ~x2 & x3, ~x3 & x4, ~x4 & x0)
        x0 ^= t1
        x1 ^= t2
        x2 ^= t3
        x3 ^= t4
        x4 ^= t0
        x1 ^= x0
        x0 ^= x4
        x3 ^= x2
        x2 = ~x2
        x0, x1, x2, x3, x4 = (v & MASK for v in (x0, x1, x2, x3, x4))
        s[0] = x0 ^ _ror(x0, 19) ^ _ror(x0, 28)
        s[1] = x1 ^ _ror(x1, 61) ^ _ror(x1, 39)
        s[2] = x2 ^ _ror(x2, 1) ^ _ror(x2, 6)
        s[3] = x3 ^ _ror(x3, 10) ^ _ror(x3, 17)
        s[4] = x4 ^ _ror(x4, 7) ^ _ror(x4, 41)


def _load(data: bytes) -> int:
    return int.from_bytes(data, "little")


def tag(key: bytes, nonce: bytes, message: bytes) -> bytes:
    if len(key) != KEY_BYTES or len(nonce) != NONCE_BYTES:
        raise ValueError("key and nonce must be 16 bytes")
    k0, k1 = _load(key[:8]), _load(key[8:])
    s = [IV, k0, k1, _load(nonce[:8]), _load(nonce[8:])]
    _permute(s, 12)
    s[3] ^= k0
    s[4] ^= k1
    if message:
        padded = message + b"\x01" + bytes(-(len(message) + 1) % RATE)
        for i in range(0, len(padded), RATE):
            s[0] ^= _load(padded[i:i + 8])
            s[1] ^= _load(padded[i + 8:i + 16])
            _permute(s, 8)
    s[4] ^= 1 << 63
    s[0] ^= 1
    s[2] ^= k0
    s[3] ^= k1
    _permute(s, 12)
    return ((s[3] ^ k0).to_bytes(8, "little") + (s[4] ^ k1).to_bytes(8, "little"))


def verify(key: bytes, nonce: bytes, message: bytes, received: bytes) -> bool:
    return hmac.compare_digest(tag(key, nonce, message), received)


def counter_nonce(session: int, counter: int) -> bytes:
    return session.to_bytes(8, "little") + counter.to_bytes(8, "little")
