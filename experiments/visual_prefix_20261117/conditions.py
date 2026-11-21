"""Resolve the shared four-arm design at each task's actual output length."""


def resolve_condition(protocol, task, name):
    setting = protocol["tasks"][task]
    arm = dict(next(c for c in protocol["conditions"] if c["name"] == name))
    arm.update(length=int(setting["length"]), steps=int(setting["steps"]))
    if arm["block"] == "full":
        arm["block"] = arm["length"]
    assert arm["length"] == arm["steps"] and arm["length"] % arm["block"] == 0
    return arm
