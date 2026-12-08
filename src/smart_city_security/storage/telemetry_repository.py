from __future__ import annotations

from collections import OrderedDict
from threading import RLock
from typing import Protocol

from smart_city_security.schemas import Telemetry


class TelemetryRepository(Protocol):
    def append(self, telemetry: Telemetry) -> None: ...
    def get(self, message_id: str, device_id: str | None = None) -> Telemetry | None: ...
    def recent(self, device_id: str, limit: int = 100) -> list[Telemetry]: ...


class InMemoryTelemetryRepository:

    def __init__(self, maximum_messages: int | None = None) -> None:
        if maximum_messages is not None and maximum_messages < 1:
            raise ValueError("maximum_messages must be positive")
        self.maximum_messages = maximum_messages
        self._messages: OrderedDict[tuple[str, str], Telemetry] = OrderedDict()
        self._devices: dict[str, OrderedDict[str, Telemetry]] = {}
        self._lock = RLock()

    def append(self, telemetry: Telemetry) -> None:
        key = (telemetry.device_id, telemetry.message_id)
        with self._lock:
            if key in self._messages:
                raise ValueError(f"Duplicate message: {telemetry.message_id}")
            self._messages[key] = telemetry
            self._devices.setdefault(telemetry.device_id, OrderedDict())[telemetry.message_id] = telemetry
            if self.maximum_messages is not None and len(self._messages) > self.maximum_messages:
                (device_id, message_id), _ = self._messages.popitem(last=False)
                del self._devices[device_id][message_id]
                if not self._devices[device_id]:
                    del self._devices[device_id]

    def get(self, message_id: str, device_id: str | None = None) -> Telemetry | None:
        with self._lock:
            if device_id is not None:
                return self._messages.get((device_id, message_id))
            return next((m for (_, mid), m in self._messages.items() if mid == message_id), None)

    def recent(self, device_id: str, limit: int = 100) -> list[Telemetry]:
        if limit < 1:
            return []
        with self._lock:
            return list(self._devices.get(device_id, {}).values())[-limit:]
