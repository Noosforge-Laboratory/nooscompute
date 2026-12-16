"""Test-only stand-in for Google. Reads its answers from state.json next to $NOOS_FAKE_STATE."""
import json, os, sys

path = os.environ["NOOS_FAKE_STATE"]
state = json.load(open(path))
req = json.load(sys.stdin)
cmd, profile = req["command"], req.get("profile")
data = {}
if cmd == "login_start":
    data = {"auth_url": "https://accounts.google.com/x", "state": "s", "code_verifier": "v"}
elif cmd == "login_finish":
    data = {"subject": req["code"], "email": req["code"] + "@example.com"}
    state["profiles"][profile] = req["code"]
    json.dump(state, open(path, "w"))
elif cmd == "assignments":
    subject = state["profiles"].get(profile)
    if subject in state["signed_out"]:
        json.dump({"ok": False, "error": {"kind": "auth_required", "message": "Sign in again."}}, sys.stdout)
        sys.exit()
    data = {"assignments": state["assignments"].get(subject, [])}
elif cmd == "usage":
    data = {"paid_units": 0.0}
json.dump({"ok": True, "data": data}, sys.stdout)
