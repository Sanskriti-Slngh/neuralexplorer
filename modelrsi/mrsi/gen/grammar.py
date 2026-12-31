"""Proposal language, generated from the operator registry view (docs/UNIFIED_GENERATOR_DESIGN.md §4.4, §9.5). No category is
written here: adding an operator to the registry adds it to the language.

  {"proposals": [{"rationale": str, "changes": [Change, ...] (1-3), "expected_gain": float}], "gaps": [Gap, ...]}
  Change := {"op": "name@version", "args": {...}}          level 1 (apply)          enabled
          | {"compose": {...}}                              level 2                  parsed, refused
          | {"extend": {...}}                               level 3                  parsed, refused unconditionally
  Gap    := {"signal": str, "needed": str, "why": str}     a capability the library lacks (logged; research output)

Parsing is strict: a value must be legal for its descriptor, and a setting may not be "changed" to its current value, whether the
model writes it as a number or as a string (the legacy parser accepted that; recorded H2 results keep the legacy behaviour)."""
import json
import re

from ..ops.descriptor import DescriptorError

MAX_CHANGES = 3
ENABLED_LEVELS = (1,)


def render_library(view):
    return "\n".join(d.render() for d in view)


FORMAT = """Reply with JSON only, in this form (no comments):
{"proposals": [{"rationale": "<cause you found and why this fixes it>", "changes": [{"op": "<operator@version>", "args": {<arguments>}}], "expected_gain": <number>}],
 "gaps": [{"signal": "<observed failure>", "needed": "<capability no listed operator provides>", "why": "<why the listed operators cannot do it>"}]}
Each proposal has 1 to 3 changes using ONLY the listed operators and legal arguments. If the reply starts with a "focus", propose a
change to operators with that tag. "gaps" may be empty."""


def _json_blocks(text):
    text = re.sub(r"<think>.*?</think>", " ", text, flags=re.S)
    text = re.sub(r"```(?:json)?", " ", text)
    i = text.find("{")
    while i >= 0:
        depth, j = 0, i
        for j in range(i, len(text)):
            depth += {"{": 1, "}": -1}.get(text[j], 0)
            if depth == 0:
                break
        try:
            yield json.loads(text[i:j + 1])
        except ValueError:
            pass
        i = text.find("{", j + 1)


def current_value(system, desc, impl):
    return system[impl["family"]][impl["setting"]] if desc.kind == "setting" else None


def parse(text, registry, system):
    """-> (proposals, refused, gaps). proposals: [{"rationale", "changes": [(key, args)], "expected_gain"}], legal for their descriptors."""
    view = {d.key: d for d in registry.view()}
    proposals, refused, gaps = [], [], []
    for block in _json_blocks(text):
        if not isinstance(block, dict) or "proposals" not in block:
            continue
        for g in block.get("gaps") or []:
            if isinstance(g, dict) and g.get("needed"):
                gaps.append({k: str(g.get(k, ""))[:300] for k in ("signal", "needed", "why")})
        for p in block.get("proposals") or []:
            if not isinstance(p, dict):
                continue
            changes, why = [], None
            raw = p.get("changes") or []
            if not isinstance(raw, list) or not 1 <= len(raw) <= MAX_CHANGES:
                refused.append({"proposal": p, "reason": f"needs 1 to {MAX_CHANGES} changes"})
                continue
            for c in raw:
                if not isinstance(c, dict):
                    why = "a change must be an object"
                elif "compose" in c:
                    why = "level 2 (compose) is not enabled"
                elif "extend" in c:
                    why = "level 3 (create a new operator) is not enabled"
                elif c.get("op") not in view:
                    why = f"unknown or unavailable operator {c.get('op')!r}"
                else:
                    d = view[c["op"]]
                    try:
                        args = d.args_ok(c.get("args") or {})
                    except DescriptorError as x:
                        why = str(x)
                    else:
                        _, impl = registry.runtime(d.key)
                        if d.kind == "setting" and current_value(system, d, impl) == args["value"] and type(current_value(system, d, impl)) is type(args["value"]):
                            why = f"{d.key}: value is already {args['value']!r}"
                        else:
                            changes.append((d.key, args))
                if why:
                    break
            if why:
                refused.append({"proposal": p, "reason": why})
                continue
            if len({k for k, _ in changes}) != len(changes):
                refused.append({"proposal": p, "reason": "an operator appears twice"})
                continue
            eg = p.get("expected_gain", 0.0)
            proposals.append({"rationale": str(p.get("rationale", ""))[:600], "changes": changes,
                              "expected_gain": float(eg) if isinstance(eg, (int, float)) and not isinstance(eg, bool) else 0.0})
    return proposals, refused, gaps
