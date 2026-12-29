"""Distinguish a requested action from the inputs actually accepted by its controller."""

from functools import wraps


class Audit:
    def __init__(self, driver):
        object.__setattr__(self, "_driver", driver)
        object.__setattr__(self, "_events", [])
        object.__setattr__(self, "_requested", False)

    def __getattr__(self, name):
        return getattr(self._driver, name)

    def __setattr__(self, name, value):
        if name.startswith("_"):
            object.__setattr__(self, name, value)
        else:
            setattr(self._driver, name, value)

    def _send(self, method, key, args, kwargs):
        ok = getattr(self._driver, method)(key, *args, **kwargs)
        self._events.append(
            {
                "key": key if method == "send_key" else "<text>",
                "accepted": bool(ok),
                "requested": self._requested,
            }
        )
        return ok

    def send_key(self, key, *args, **kwargs):
        return self._send("send_key", key, args, kwargs)

    def send_text(self, text, *args, **kwargs):
        return self._send("send_text", text, args, kwargs)

    def summary(self, action, prior):
        chosen = [i for i in self._events if i["requested"]]
        accepted = sum(i["accepted"] for i in chosen)
        reason = None
        if not chosen:
            status = "skipped"
            if action == "CANCEL" and prior not in ("MODAL", "INVENTORY"):
                reason = "cancel_guard"
            elif prior != "GAMEPLAY":
                reason = "no_input_on_current_screen"
            else:
                reason = "no_input_requested_by_action"
        elif not accepted:
            status, reason = "failed", "controller_rejected"
        elif accepted < len(chosen):
            status, reason = "partial", "some_keys_rejected"
        else:
            status = "executed"
        return dict(
            action=action,
            before=prior,
            status=status,
            reason=reason,
            accepted_keys=accepted,
            attempted_keys=len(chosen),
            events=self._events,
        )


def audit_step(step):
    @wraps(step)
    def wrapped(env, action_idx):
        controller = env.controller
        prior = getattr(env, "_last_screen_type", None)
        env.controller = audit = Audit(controller)
        env._action_audit = None
        try:
            state, reward, done, info = step(env, action_idx)
        finally:
            env.controller = controller
        env._action_audit = audit.summary(env._last_action, prior)
        env._action_audit["after"] = state.get("screen_type")
        info["input_audit"] = env._action_audit
        info["input_counts"] = {env._action_audit["status"]: 1}
        return state, reward, done, info

    return wrapped
