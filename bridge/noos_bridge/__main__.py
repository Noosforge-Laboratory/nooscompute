"""One JSON request on stdin, one JSON response on stdout.

Every use of google-colab-cli lives in this module because that package does not
promise a stable Python API. Secrets travel over pipes, never argv or logs.
"""

import json
import os
import sys
import uuid
from importlib import resources

os.environ.setdefault("OAUTHLIB_RELAX_TOKEN_SCOPE", "1")

import keyring
import requests
from colab_cli.auth import PUBLIC_SCOPES, REMOTE_REDIRECT_URI
from colab_cli.client import (
    Client,
    ColabRequestError,
    Prod,
    TooManyAssignmentsError,
)
from colab_cli.commands.session import resolve_runtime_options
from colab_cli.utils import get_status_code
from google.auth.exceptions import RefreshError, TransportError
from google.auth.transport.requests import AuthorizedSession, Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from oauthlib.oauth2 import OAuth2Error

SERVICE = "nooscompute"
USERINFO = "https://openidconnect.googleapis.com/v1/userinfo"


class BridgeError(Exception):
    def __init__(self, kind, message):
        super().__init__(message)
        self.kind = kind


def _key(profile):
    return f"colab:{uuid.UUID(profile)}"


def _flow(**kwargs):
    config = json.loads(resources.files("colab_cli").joinpath("oauth_config.json").read_text())
    flow = InstalledAppFlow.from_client_config(config, PUBLIC_SCOPES, **kwargs)
    flow.redirect_uri = REMOTE_REDIRECT_URI
    return flow


def _credentials(profile):
    raw = keyring.get_password(SERVICE, _key(profile))
    if not raw:
        raise BridgeError("auth_required", "No saved sign-in for this account profile.")
    creds = Credentials.from_authorized_user_info(json.loads(raw), PUBLIC_SCOPES)
    if not creds.valid:
        creds.refresh(Request())
        keyring.set_password(SERVICE, _key(profile), creds.to_json())
    return creds


def _client(profile):
    return Client(Prod(), AuthorizedSession(_credentials(profile)))


def _proxy(info):
    return {
        "url": info.url,
        "token": info.token,
        "expires_in": info.token_expires_in_seconds,
    }


def login_start(_):
    flow = _flow()
    url, state = flow.authorization_url(
        prompt="consent select_account", token_usage="remote"
    )
    return {"auth_url": url, "state": state, "code_verifier": flow.code_verifier}


def login_finish(req):
    flow = _flow(state=req["state"], code_verifier=req["code_verifier"])
    flow.fetch_token(code=req["code"].strip())
    creds = flow.credentials
    info = AuthorizedSession(creds).get(USERINFO, timeout=30)
    info.raise_for_status()
    user = info.json()
    if req.get("expect_subject") not in (None, user["sub"]):
        raise BridgeError("wrong_account", "That is a different Google account than this profile.")
    keyring.set_password(SERVICE, _key(req["profile"]), creds.to_json())
    return {"subject": user["sub"], "email": user.get("email")}


def logout(req):
    try:
        keyring.delete_password(SERVICE, _key(req["profile"]))
    except keyring.errors.PasswordDeleteError:
        pass
    return {}


def assignments(req):
    return {
        "assignments": [
            {
                "endpoint": a.endpoint,
                "accelerator": a.accelerator.value,
                "variant": a.variant.name,
                "shape": a.machine_shape.name,
                "proxy": _proxy(a.runtime_proxy_info),
            }
            for a in _client(req["profile"]).list_assignments()
        ]
    }


def usage(req):
    info = _client(req["profile"]).get_consumption_user_info()
    return {
        "paid_units": info.paid_compute_units_balance,
        "hourly_rate": info.consumption_rate_hourly,
        "assignments": info.assignments_count,
    }


def assign(req):
    variant, accelerator, shape = resolve_runtime_options(gpu=req.get("gpu"))
    res = _client(req["profile"]).assign(
        uuid.uuid4(), variant=variant, accelerator=accelerator, shape=shape
    )
    return {"endpoint": res.endpoint, "proxy": _proxy(res.runtime_proxy_info)}


def unassign(req):
    _client(req["profile"]).unassign(req["endpoint"])
    return {}


COMMANDS = {
    f.__name__: f
    for f in (login_start, login_finish, logout, assignments, usage, assign, unassign)
}


def handle(req):
    try:
        command = COMMANDS.get(req.get("command"))
        if command is None:
            raise BridgeError("bad_request", "Unknown bridge command.")
        return {"ok": True, "data": command(req)}
    except BridgeError as e:
        kind, message = e.kind, str(e)
    except RefreshError:
        kind, message = "auth_required", "Google rejected the saved sign-in. Sign in again."
    except OAuth2Error as e:
        kind, message = "auth_failed", f"Google rejected the authorization code ({e.error})."
    except TooManyAssignmentsError:
        kind = "quota"
        message = "Colab refused the runtime: too many sessions, or a temporary usage or capacity limit."
    except ColabRequestError as e:
        status = get_status_code(e)
        kind = "auth_required" if status == 401 else "rejected"
        message = f"Colab returned HTTP {status}."
    except (requests.RequestException, TransportError) as e:
        kind, message = "network", f"Could not reach Google ({type(e).__name__})."
    except keyring.errors.KeyringError as e:
        kind, message = "keyring", f"System keyring unavailable ({type(e).__name__})."
    except Exception as e:  # The controller must always get a structured answer.
        # Exception text can embed tokens or URLs, so only the type is reported.
        kind, message = "internal", f"Bridge failure ({type(e).__name__})."
    return {"ok": False, "error": {"kind": kind, "message": message}}


if __name__ == "__main__":
    # Library prints go to stderr so stdout stays a single JSON document.
    out, sys.stdout = sys.stdout, sys.stderr
    json.dump(handle(json.load(sys.stdin)), out)
