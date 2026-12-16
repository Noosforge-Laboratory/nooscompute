import json
import uuid
from urllib.parse import parse_qs, urlparse

import keyring
import pytest
from colab_cli.client import ListedAssignments, TooManyAssignmentsError
from google.auth.exceptions import RefreshError
from keyring.backend import KeyringBackend

from noos_bridge import __main__ as bridge


class MemoryKeyring(KeyringBackend):
    priority = 1

    def __init__(self):
        super().__init__()
        self.data = {}

    def get_password(self, service, username):
        return self.data.get((service, username))

    def set_password(self, service, username, password):
        self.data[(service, username)] = password

    def delete_password(self, service, username):
        if self.data.pop((service, username), None) is None:
            raise keyring.errors.PasswordDeleteError()


@pytest.fixture(autouse=True)
def store():
    old, new = keyring.get_keyring(), MemoryKeyring()
    keyring.set_keyring(new)
    yield new
    keyring.set_keyring(old)


def test_login_start_uses_pkce_and_colab_scope():
    r = bridge.handle({"command": "login_start"})
    q = parse_qs(urlparse(r["data"]["auth_url"]).query)
    assert q["code_challenge_method"] == ["S256"]
    assert "colaboratory" in q["scope"][0]
    assert q["state"] == [r["data"]["state"]]


def test_missing_credentials_need_sign_in():
    r = bridge.handle({"command": "assignments", "profile": str(uuid.uuid4())})
    assert r["error"]["kind"] == "auth_required"


def test_profiles_are_isolated(store):
    a, b = str(uuid.uuid4()), str(uuid.uuid4())
    store.set_password(bridge.SERVICE, bridge._key(a), "A")
    store.set_password(bridge.SERVICE, bridge._key(b), "B")
    bridge.handle({"command": "logout", "profile": a})
    assert store.get_password(bridge.SERVICE, bridge._key(a)) is None
    assert store.get_password(bridge.SERVICE, bridge._key(b)) == "B"


def test_assignments_map_official_schema(monkeypatch):
    listed = ListedAssignments.model_validate({"assignments": [{
        "accelerator": "T4", "endpoint": "gpu-1", "variant": 1, "machineShape": 0,
        "runtimeProxyInfo": {"token": "t", "tokenExpiresInSeconds": 60, "url": "https://x"},
    }]}).assignments
    monkeypatch.setattr(bridge, "_client", lambda p: type("C", (), {"list_assignments": lambda s: listed})())
    r = bridge.handle({"command": "assignments", "profile": str(uuid.uuid4())})
    assert r["data"]["assignments"][0] == {
        "endpoint": "gpu-1", "accelerator": "T4", "variant": "GPU", "shape": "STANDARD",
        "proxy": {"url": "https://x", "token": "t", "expires_in": 60},
    }


@pytest.mark.parametrize("exc,kind", [
    (TooManyAssignmentsError("x"), "quota"),
    (RefreshError("x"), "auth_required"),
    (ValueError("secret-token"), "internal"),
])
def test_errors_are_structured_and_do_not_leak(monkeypatch, exc, kind):
    def fail(_):
        raise exc
    monkeypatch.setattr(bridge, "_client", fail)
    r = bridge.handle({"command": "assign", "gpu": "T4", "profile": str(uuid.uuid4())})
    assert r["error"]["kind"] == kind
    assert "secret-token" not in json.dumps(r)
