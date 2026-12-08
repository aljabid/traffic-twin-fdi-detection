from __future__ import annotations

import pytest

from smart_city_security.hardware.ascon_mac import counter_nonce, tag, verify
from smart_city_security.hardware.serial_bridge import Authenticator, parse

KEY = bytes(range(16))
NONCE = bytes(range(0x10, 0x20))
KAT = [
    ("", "4F9C278211BEC9316BF68F46EE8B2EC6"),
    ("30", "CCCB674FE18A09A285D6AB11B35675C0"),
    ("303132333435363738393A3B3C3D3E3F", None),
    ("303132333435363738393A3B3C3D3E3F404142434445464748494A4B4C4D4E4F", "EFC3E78B02AD9A80A6F0548C5B0BB5BA"),
]
DEVICE_KEY = bytes.fromhex("5b58c9fd8edeb8c99b0d0605a9687130")


@pytest.mark.parametrize(("ad", "expected"), [k for k in KAT if k[1]])
def test_known_answers(ad: str, expected: str) -> None:
    assert tag(KEY, NONCE, bytes.fromhex(ad)) == bytes.fromhex(expected)


def test_rejects_wrong_sizes() -> None:
    with pytest.raises(ValueError):
        tag(KEY[:15], NONCE, b"")


def signed(body: str, key: bytes = DEVICE_KEY) -> str:
    parts = body.split(",")
    return body + "," + tag(key, counter_nonce(int(parts[-2]), int(parts[-1])), body.encode()).hex().upper()


def test_board_line_verifies() -> None:
    line = "T,A1,8560,1760000008,242.0,0.118,0.000,0,1,68,028A5D10068EBF80D6E05D47F9C89F6D"
    body, _, received = line.rpartition(",")
    assert verify(DEVICE_KEY, counter_nonce(1, 68), body.encode(), bytes.fromhex(received))


def test_authenticator() -> None:
    check = Authenticator({"A1": DEVICE_KEY}).check
    first = signed("T,A1,100,1760000000,20.0,1.000,0.000,0,3,1")
    status, plain = check(first)
    assert status == "ok"
    assert plain == "T,A1,100,1760000000,20.0,1.000,0.000,0"
    assert parse(plain, 1) is not None
    assert check(first)[0] == "replay"
    tampered = first.replace(",20.0,", ",25.0,")
    assert check(tampered)[0] == "bad tag"
    assert check(signed("T,FAKE,200,1760000000,20.0,1.000,0.000,4,3,2"))[0] == "unknown device"
    assert check(signed("T,A1,300,1760000000,20.0,1.000,0.000,0,3,3", key=bytes(16)))[0] == "bad tag"
    assert check(signed("T,A1,400,1760000000,20.0,1.000,0.000,0,3,4"))[0] == "ok"
    assert check(signed("T,A1,50,1760000000,20.0,1.000,0.000,0,4,1"))[0] == "ok"
    assert check("T,A1,1,2,3")[0] == "malformed"
    assert check(signed("T,A1,60,1760000000,20.0,1.000,0.000,0,3,9"))[0] == "replay"
    assert check("T,A1,70,1760000000,20.0,1.000,0.000,0,-1,5," + "00" * 16)[0] == "malformed"
    assert check("T,A1,70,1760000000,20.0,1.000,0.000,0,4,2," + "00" * 8)[0] == "malformed"


def test_state_survives_restart(tmp_path) -> None:
    keys = tmp_path / "keys.json"
    keys.write_text('{"A1": "' + DEVICE_KEY.hex() + '"}', encoding="utf-8")
    state = tmp_path / "state.json"
    first = Authenticator.from_file(keys, state)
    line = signed("T,A1,100,1760000000,20.0,1.000,0.000,0,5,7")
    assert first.check(line)[0] == "ok"
    first.save(state)
    again = Authenticator.from_file(keys, state)
    assert again.check(line)[0] == "replay"
    assert again.check(signed("T,A1,200,1760000000,20.0,1.000,0.000,0,5,8"))[0] == "ok"
