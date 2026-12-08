import base64
import dataclasses
import json
import math
import os
import time
from types import SimpleNamespace

import joblib
import pytest
import yaml
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

from smart_city_security.config import _merge, load_config
from smart_city_security.evaluation import benchmark_backend
from smart_city_security.integration.live_service import (
    MAX_PAYLOAD_BYTES,
    LiveIngestionDaemon,
    _build_mqtt_client,
    _load_or_bootstrap_detector,
)
from smart_city_security.integration.provision_device import provision
from smart_city_security.ml_detection.registry import ModelRegistry
from smart_city_security.ml_detection.train import load_detector
from smart_city_security.network import InMemoryMQTTClient, MQTTClient
from smart_city_security.pqc import (
    ClassicalBackend,
    DeviceKey,
    PreSharedKeyChannel,
    SecureChannel,
)
from smart_city_security.pqc.replay_guard import ReplayError, ReplayGuard
from smart_city_security.pqc.secure_channel import AuthenticationError
from smart_city_security.schemas import SecureMessage, Telemetry
from smart_city_security.security.audit import AuditLog
from smart_city_security.security.device_registry import DeviceRegistry
from smart_city_security.services import (
    AlertStore,
    TelemetryIngestionService,
    TelemetryQualityPolicy,
)
from smart_city_security.storage import InMemoryTelemetryRepository, SQLiteTelemetryRepository

AES_KEY = bytes(range(32))
PRIVATE_KEY = ec.generate_private_key(ec.SECP256R1())
PRIVATE_PEM = PRIVATE_KEY.private_bytes(
    serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
)
PUBLIC_PEM = PRIVATE_KEY.public_key().public_bytes(
    serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
)
DAEMON_CONFIG = {
    "seed": 42,
    "simulation": {"devices": 3, "messages_per_device": 10},
    "network": {"mode": "simulated", "topic": "smart-city/telemetry"},
    "security": {"backend": "none"},
    "digital_twin": {"history_window": 8},
    "ml": {"model": "isolation_forest", "contamination": 0.15, "include_divergence": True},
}


def telemetry(sequence=1, **overrides):
    values = {
        "device_id": "d1",
        "position": 1.0,
        "speed": 30.0,
        "intersection_id": "i1",
        "occupancy": 0.3,
        "signal_state": "green",
        "sequence_number": sequence,
    }
    values.update(overrides)
    return Telemetry.create(**values)


def preshared(**options):
    return PreSharedKeyChannel([DeviceKey("d1", AES_KEY, PUBLIC_PEM)], **options)


def test_revoked_device_is_rejected_by_the_receiver():
    registry, audit = DeviceRegistry(), AuditLog()
    registry.enroll("d1", "vehicle")
    channel = SecureChannel(ClassicalBackend(), registry=registry, audit=audit)
    message = channel.protect(telemetry())
    registry.revoke("d1")
    with pytest.raises(AuthenticationError, match="revoked"):
        channel.unprotect(message)
    assert [event.event for event in audit.events] == ["message_rejected"]
    assert not channel.sessions.sessions


def test_revoked_preshared_device_is_rejected_by_the_receiver():
    registry = DeviceRegistry()
    registry.enroll("d1", "vehicle")
    channel = preshared(registry=registry)
    channel.unprotect(channel.protect(telemetry(1), AES_KEY, PRIVATE_PEM))
    registry.revoke("d1")
    with pytest.raises(AuthenticationError, match="revoked"):
        channel.unprotect(channel.protect(telemetry(2), AES_KEY, PRIVATE_PEM))


def test_revocation_reaches_provisioned_devices_in_the_daemon(tmp_path):
    written = provision("esp-1", tmp_path)
    fragment = yaml.safe_load(written["config"].read_text())
    fragment["security"]["replay_state"] = str(tmp_path / "replay.db")
    entry = fragment["security"]["preshared_keys"][0]
    key = base64.b64decode(entry["aes_key_b64"])
    config = _merge(_merge(DAEMON_CONFIG, fragment), {"identity": {"require_enrollment": True}})
    daemon = LiveIngestionDaemon(config)
    daemon.start()
    try:
        device = PreSharedKeyChannel([DeviceKey("esp-1", key, entry["public_key_pem"].encode())])
        for sequence in (1, 2):
            message = device.protect(
                telemetry(sequence, device_id="esp-1"), key, written["private_key"].read_bytes()
            )
            daemon.mqtt_client.publish(config["network"]["topic"], message.to_bytes())
            daemon.registry.revoke("esp-1")
        counters = daemon.metrics.snapshot()["counters"]
        assert counters["telemetry_received_total"] == 1
        assert counters["telemetry_undecodable_total"] == 1
    finally:
        daemon.stop()


def test_forged_device_ids_do_not_create_keys():
    backend = ClassicalBackend()
    channel = SecureChannel(backend)
    message = channel.protect(telemetry())
    for index in range(20):
        with pytest.raises(AuthenticationError):
            channel.unprotect(dataclasses.replace(message, device_id=f"ghost-{index}"))
    assert list(backend._signing_keys) == ["d1"]


def test_old_sessions_are_dropped():
    channel = SecureChannel(ClassicalBackend(), max_messages=1)
    for sequence in range(10):
        channel.protect(telemetry(sequence))
    assert len(channel.sessions.sessions) == 1


def test_replay_state_survives_a_restart(tmp_path):
    state = tmp_path / "state" / "replay.db"
    first = preshared(replay_state_path=state)
    message = first.protect(telemetry(), AES_KEY, PRIVATE_PEM)
    first.unprotect(message)
    first.replay_guard.close()
    second = preshared(replay_state_path=state)
    try:
        with pytest.raises(ReplayError, match="Non-increasing"):
            second.unprotect(message)
        second.unprotect(second.protect(telemetry(2), AES_KEY, PRIVATE_PEM))
    finally:
        second.replay_guard.close()


def test_replay_state_stays_bounded():
    guard = ReplayGuard(30)
    for index in range(2000):
        guard.validate(f"d{index}", "s", index.to_bytes(12, "big"), 1, float(index), now=float(index))
    assert len(guard._nonces) <= 100
    assert len(guard._sequences) <= 100


def test_replay_is_caught_until_the_window_closes():
    guard = ReplayGuard(30)
    guard.validate("d1", "s", b"a", 5, timestamp=130.0, now=100.0)
    for now in (101.0, 131.0, 159.9, 160.0):
        with pytest.raises(ReplayError):
            guard.validate("d1", "s", b"a", 5, timestamp=130.0, now=now)
    with pytest.raises(ReplayError, match="window"):
        guard.validate("d1", "s", b"a", 5, timestamp=130.0, now=160.1)


@pytest.mark.parametrize("timestamp", [math.nan, math.inf, -math.inf])
def test_non_finite_timestamps_are_rejected(timestamp):
    with pytest.raises(ReplayError):
        ReplayGuard().validate("d1", "s", b"a", 1, timestamp)
    message = preshared().protect(telemetry(), AES_KEY, PRIVATE_PEM, timestamp=timestamp)
    with pytest.raises(ValueError):
        SecureMessage.from_bytes(message.to_bytes())


@pytest.mark.parametrize(
    "payload",
    [
        b"\xff\xfe",
        b"[1]",
        b"null",
        b"[" * 60_000,
        b"x" * (MAX_PAYLOAD_BYTES + 1),
        json.dumps({**telemetry().to_dict(), "speed": "fast"}).encode(),
        json.dumps({**telemetry().to_dict(), "device_id": 7}).encode(),
        json.dumps({**telemetry().to_dict(), "sequence_number": True}).encode(),
    ],
    ids=["bytes", "list", "null", "nested", "oversized", "text-speed", "number-id", "bool-sequence"],
)
def test_daemon_survives_hostile_payloads(payload):
    daemon = LiveIngestionDaemon(dict(DAEMON_CONFIG))
    daemon._on_message(payload)
    assert daemon.metrics.snapshot()["counters"] == {"telemetry_undecodable_total": 1}


@pytest.mark.parametrize(
    "overrides",
    [
        {"speed": 500.0},
        {"speed": -40.0},
        {"speed": math.nan},
        {"occupancy": 7.0},
        {"occupancy": -0.1},
    ],
)
def test_impossible_values_are_rejected(overrides):
    assert not TelemetryQualityPolicy().assess(telemetry(**overrides)).accepted


def test_accepted_warnings_are_audited():
    audit = AuditLog()
    repository = InMemoryTelemetryRepository()
    twin = SimpleNamespace(observe=lambda message: message)
    service = TelemetryIngestionService(
        repository, twin, audit=audit, quality_policy=TelemetryQualityPolicy()
    )
    result = service.ingest(telemetry(signal_state="flashing"))
    assert result.telemetry.signal_state == "unknown"
    warning = next(event for event in audit.events if event.event == "telemetry_quality_warning")
    assert warning.detail == "SIGNAL_STATE"


def test_message_ids_are_scoped_to_the_device(tmp_path):
    for repository in (InMemoryTelemetryRepository(), SQLiteTelemetryRepository(tmp_path / "t.db")):
        repository.append(telemetry(device_id="evil", message_id="d1-0002"))
        repository.append(telemetry(device_id="d1", message_id="d1-0002"))
        assert repository.get("d1-0002").device_id == "evil"
        assert repository.get("d1-0002", "d1").device_id == "d1"
        with pytest.raises(ValueError, match="Duplicate"):
            repository.append(telemetry(device_id="d1", message_id="d1-0002"))
        if isinstance(repository, SQLiteTelemetryRepository):
            repository.close()


def test_in_memory_stores_are_bounded():
    repository = InMemoryTelemetryRepository(3)
    for sequence in range(5):
        repository.append(telemetry(sequence, device_id=f"d{sequence % 2}", message_id=str(sequence)))
    assert repository.get("0") is None
    assert [m.message_id for m in repository.recent("d0")] == ["2", "4"]
    audit = AuditLog(keep_in_memory=3)
    for index in range(5):
        audit.record("event", str(index))
    assert [event.device_id for event in audit.events] == ["2", "3", "4"]
    assert AlertStore(maximum=3).items.maxlen == 3


def test_model_artifact_must_match_its_registered_hash(tmp_path):
    artifact = tmp_path / "model.joblib"
    joblib.dump({"detector": "original"}, artifact)
    registry_path = tmp_path / "registry.json"
    registry = ModelRegistry(registry_path)
    registry.register("isolation_forest", "1", artifact, "f1", "d1")
    for status in ("approved", "shadow", "canary", "production"):
        registry.transition("isolation_forest", "1", status)
    config = {**DAEMON_CONFIG, "deployment": {"model_registry": str(registry_path)}}
    assert _load_or_bootstrap_detector(config) == {"detector": "original"}
    joblib.dump({"detector": "replaced"}, artifact)
    with pytest.raises(ValueError, match="SHA-256"):
        _load_or_bootstrap_detector(config)
    assert load_detector(artifact) == {"detector": "replaced"}


def test_plaintext_mqtt_needs_an_explicit_choice():
    remote = {"network": {"mode": "mqtt", "broker": "broker.example", "port": 1883}}
    with pytest.raises(ValueError, match="without TLS"):
        _build_mqtt_client(remote)
    assert isinstance(_build_mqtt_client(_merge(remote, {"network": {"allow_plaintext": True}})), MQTTClient)
    assert isinstance(_build_mqtt_client(_merge(remote, {"network": {"broker": "localhost"}})), MQTTClient)
    assert load_config("configs/field_trial.yaml")["network"]["allow_plaintext"] is True


def test_health_follows_the_broker_connection():
    daemon = LiveIngestionDaemon(dict(DAEMON_CONFIG))
    assert not daemon.health.status().ready
    daemon.start()
    assert daemon.health.status().ready
    daemon.mqtt_client.connected = False
    assert not daemon.health.status().ready
    daemon.stop()
    assert isinstance(daemon.mqtt_client, InMemoryMQTTClient)


def test_mqtt_client_keeps_topics_separate_and_resubscribes():
    client = MQTTClient(client_id="test")
    received = []
    client.subscribe("a", lambda payload: received.append(("a", payload)))
    client.subscribe("b", lambda payload: received.append(("b", payload)), qos=2)
    for topic in ("a", "b"):
        message = SimpleNamespace(topic=topic, payload=topic.encode())
        for callback in client.client._on_message_filtered.iter_match(topic):
            callback(client.client, None, message)
    assert received == [("a", b"a"), ("b", b"b")]
    calls = []
    broker = SimpleNamespace(subscribe=lambda topic, qos: calls.append((topic, qos)))
    client._on_connect(broker, None, None, SimpleNamespace(is_failure=True), None)
    assert calls == []
    client._on_connect(broker, None, None, SimpleNamespace(is_failure=False), None)
    assert calls == [("a", 1), ("b", 2)]
    assert client.connected is False


def test_benchmark_excludes_library_start_up():
    class SlowStart(ClassicalBackend):
        calls = 0

        def sign(self, device_id, payload):
            self.calls += 1
            if self.calls == 1:
                time.sleep(0.2)
            return super().sign(device_id, payload)

    assert benchmark_backend(SlowStart(), 5).sign_ms < 20


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
def test_provisioned_secrets_are_private(tmp_path):
    for path in provision("esp-1", tmp_path, config_out=tmp_path / "run.local.yaml").values():
        assert path.stat().st_mode & 0o077 == 0


def test_provisioning_replaces_existing_files(tmp_path):
    before = provision("esp-1", tmp_path)["private_key"].read_bytes()
    after = provision("esp-1", tmp_path)["private_key"].read_bytes()
    assert before != after


def test_api_handles_hostile_and_repeated_requests():
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from smart_city_security.api import create_app

    registry = DeviceRegistry()
    client = TestClient(create_app(admin_token="secret", registry=registry), raise_server_exceptions=False)
    headers = {"Authorization": "Bearer secret"}
    body = {"device_id": "d1", "device_type": "vehicle"}
    assert client.get("/v1/alerts", headers={"Authorization": b"Bearer \xe9"}).status_code == 401
    assert client.get("/openapi.json").status_code == 404
    assert client.post("/v1/devices", json=body, headers=headers).status_code == 201
    assert client.post("/v1/devices", json=body, headers=headers).status_code == 409
    registry.report_lost("d1")
    assert client.post("/v1/devices/d1/revoke", headers=headers).status_code == 409
    assert client.post("/v1/devices/d2/revoke", headers=headers).status_code == 404


def test_api_listens_on_localhost_by_default(monkeypatch):
    uvicorn = pytest.importorskip("uvicorn")
    from smart_city_security.api import run

    hosts = []
    monkeypatch.setattr(uvicorn, "run", lambda app, host, port: hosts.append(host))
    monkeypatch.setenv("SMART_CITY_ADMIN_TOKEN", "secret")
    monkeypatch.delenv("SMART_CITY_API_HOST", raising=False)
    run.main()
    monkeypatch.setenv("SMART_CITY_API_HOST", "0.0.0.0")
    run.main()
    assert hosts == ["127.0.0.1", "0.0.0.0"]
