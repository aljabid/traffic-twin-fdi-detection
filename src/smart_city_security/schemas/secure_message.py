from __future__ import annotations

import base64
import json
import math
from dataclasses import asdict, dataclass


@dataclass(slots=True)
class SecureMessage:
    algorithm: str
    device_id: str
    session_id: str
    sequence_number: int
    timestamp: float
    nonce: bytes
    ciphertext: bytes
    signature: bytes

    def to_bytes(self) -> bytes:
        data = asdict(self)
        for field in ("nonce", "ciphertext", "signature"):
            data[field] = base64.b64encode(data[field]).decode()
        return json.dumps(data, sort_keys=True, separators=(",", ":")).encode()

    @classmethod
    def from_bytes(cls, value: bytes) -> SecureMessage:
        data = json.loads(value.decode())
        if not isinstance(data, dict):
            raise ValueError("secure message must be a JSON object")
        for field in ("nonce", "ciphertext", "signature"):
            data[field] = base64.b64decode(data[field], validate=True)
        message = cls(**data)
        for field in ("algorithm", "device_id", "session_id"):
            if not isinstance(getattr(message, field), str):
                raise ValueError(f"{field} must be a string")
        if type(message.sequence_number) is not int:
            raise ValueError("sequence_number must be an integer")
        if type(message.timestamp) not in (int, float) or not math.isfinite(message.timestamp):
            raise ValueError("timestamp must be a finite number")
        return message

    def signing_bytes(self) -> bytes:
        unsigned = {
            "algorithm": self.algorithm,
            "device_id": self.device_id,
            "session_id": self.session_id,
            "sequence_number": self.sequence_number,
            "timestamp": self.timestamp,
            "nonce": base64.b64encode(self.nonce).decode(),
            "ciphertext": base64.b64encode(self.ciphertext).decode(),
        }
        return json.dumps(unsigned, sort_keys=True, separators=(",", ":")).encode()
