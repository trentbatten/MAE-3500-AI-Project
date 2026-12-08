"""
vision.py - reads a screenshot of a Merchant's-analysis problem and returns a structured
`Problem`. The model is used ONLY for perception (transcription + mapping to variable names);
it is told not to calculate. All maths is done by merchant_core.

Uses the Anthropic Messages API with a forced tool call, so the reply is guaranteed-shape JSON.
Standard library only for networking (urllib); Pillow only for image handling.
"""
from __future__ import annotations
import base64
import concurrent.futures as cf
import io
import json
import time
import urllib.error
import urllib.request

import merchant_core as mc

API_URL = "https://api.anthropic.com/v1/messages"
DEFAULT_MODEL = "claude-sonnet-5-5"


class VisionError(RuntimeError):
    pass


_GLOSSARY = "\n".join(f"  {k:6s} = {v[2]}" for k, v in mc.VARS.items())

SYSTEM = f"""You are the perception front-end of a Merchant's-circle (orthogonal metal cutting) solver.
Your ONLY job is to read the problem in the image and transcribe it into the structured tool call.
DO NOT solve the problem and DO NOT compute any value that is not printed in the image.

Variable names you must use:
{_GLOSSARY}

Mapping rules:
- feed / feed per revolution / uncut chip thickness -> t0 ; depth of cut / width of cut -> w ;
  chip thickness after cutting / deformed chip thickness -> tc.
- "chip thickness ratio" or "cutting ratio" -> r ; "chip compression ratio" -> zeta.
- rake angle -> alpha ; shear angle -> phi ; friction angle -> beta ; friction coefficient -> mu.
- cutting force / force in the direction of cutting -> Fc ; thrust force / feed force -> Ft.
- cutting speed -> V ; spindle speed -> rpm ; workpiece diameter -> D.
- power -> Pc (use unit 'hp' or 'kW' or 'W' as printed) ; specific energy -> u.
- Copy each value with the unit EXACTLY as printed (in, mm, lbf, N, ft/min, m/min, deg, hp ...).
  Use unit 'deg' for angles. If a quantity is dimensionless leave unit empty.
- Include values that appear only in a figure/diagram if they are labelled.
- 'targets' = every quantity the question asks to find (all sub-parts a, b, c ...).
- use_merchant_equation = true ONLY if the text says to use/assume Merchant's equation
  (or the shear angle must be predicted from rake and friction angles). Otherwise false.
- unit_system = 'US' if the problem uses inch / lbf / ft/min / hp, else 'SI'.
- If any digit or symbol is hard to read, still give your best reading and describe the doubt in 'unclear'.
- 'evidence' = the short phrase from the image that the number came from.
"""

TOOL = {
    "name": "submit_problem",
    "description": "Submit the transcribed Merchant's-analysis problem.",
    "input_schema": {
        "type": "object",
        "properties": {
            "problem_text": {"type": "string", "description": "Full verbatim transcription of the problem text."},
            "unit_system": {"type": "string", "enum": ["SI", "US"]},
            "givens": {"type": "array", "items": {"type": "object", "properties": {
                "name": {"type": "string", "enum": list(mc.VARS)},
                "value": {"type": "number"},
                "unit": {"type": "string"},
                "evidence": {"type": "string"}},
                "required": ["name", "value", "unit"]}},
            "targets": {"type": "array", "items": {"type": "string", "enum": list(mc.VARS)}},
            "use_merchant_equation": {"type": "boolean"},
            "assumptions": {"type": "array", "items": {"type": "string"}},
            "unclear": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["problem_text", "unit_system", "givens", "targets", "use_merchant_equation"],
    },
}


def image_payload(img, max_side: int = 1568):
    """PIL image -> (media_type, base64). Downscales very large screenshots."""
    img = img.convert("RGB")
    if max(img.size) > max_side:
        k = max_side / max(img.size)
        img = img.resize((round(img.width * k), round(img.height * k)))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "image/png", base64.b64encode(buf.getvalue()).decode()


def _post(body: dict, api_key: str, timeout: int = 120) -> dict:
    data = json.dumps(body).encode()
    hdr = {"content-type": "application/json", "x-api-key": api_key, "anthropic-version": "2023-06-01"}
    for attempt in range(4):
        req = urllib.request.Request(API_URL, data=data, headers=hdr, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")[:400]
            if e.code in (429, 500, 502, 503, 529) and attempt < 3:
                time.sleep(2 ** attempt)
                continue
            raise VisionError(f"API error {e.code}: {msg}")
        except urllib.error.URLError as e:
            raise VisionError(f"Cannot reach the API ({e.reason}). Check the internet connection, "
                              f"or type the givens manually in the editor.")
    raise VisionError("API kept failing after retries.")


def _extract_once(img, api_key, model):
    mt, b64 = image_payload(img)
    body = {"model": model, "max_tokens": 2500, "system": SYSTEM, "tools": [TOOL],
            "tool_choice": {"type": "tool", "name": "submit_problem"},
            "messages": [{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": mt, "data": b64}},
                {"type": "text", "text": "Transcribe this problem and submit it with the tool."}]}]}
    resp = _post(body, api_key)
    for blk in resp.get("content", []):
        if blk.get("type") == "tool_use" and blk.get("name") == "submit_problem":
            return blk["input"]
    raise VisionError("The model did not return a structured problem.")


def to_problem(d: dict) -> mc.Problem:
    p = mc.Problem(text=d.get("problem_text", ""), system=d.get("unit_system", "SI"),
                   merchant=bool(d.get("use_merchant_equation")))
    for g in d.get("givens", []):
        n = mc.canon_name(str(g.get("name", "")))
        if n is None:
            p.notes.append(f"ignored unknown quantity {g.get('name')!r}")
            continue
        p.givens.append((n, float(g["value"]), g.get("unit", "") or ""))
    p.targets = [t for t in (mc.canon_name(x) for x in d.get("targets", [])) if t]
    p.notes += [f"assumption: {a}" for a in d.get("assumptions", [])]
    p.notes += [f"UNCLEAR in image: {a}" for a in d.get("unclear", [])]
    return p


def _signature(p: mc.Problem) -> dict:
    sig = {}
    for n, v, u in p.givens:
        try:
            sig[n] = mc.to_canonical(n, v, u)[0]
        except ValueError:
            sig[n] = (v, u)
    return sig


def extract(img, api_key: str, model: str = DEFAULT_MODEL, votes: int = 2):
    """Read the image `votes` times independently. Returns (Problem, conflicts[list of str])."""
    if not api_key:
        raise VisionError("No API key. Paste your Anthropic API key at the top (or set ANTHROPIC_API_KEY).")
    votes = max(1, votes)
    with cf.ThreadPoolExecutor(max_workers=votes) as ex:
        raws = list(ex.map(lambda _: _extract_once(img, api_key, model), range(votes)))
    probs = [to_problem(r) for r in raws]
    main, conflicts = probs[0], []
    sigs = [_signature(p) for p in probs]
    for n in sorted(set().union(*sigs)):
        vals = [s.get(n) for s in sigs]
        ok = all(isinstance(x, float) for x in vals) and all(abs(x - vals[0]) <= 1e-6 * max(1, abs(vals[0])) for x in vals)
        if not ok:
            conflicts.append(f"{n}: the {votes} readings disagree -> {vals}")
    if len({tuple(sorted(p.targets)) for p in probs}) > 1:
        conflicts.append("the readings disagree about WHAT TO FIND: " + " | ".join(",".join(p.targets) for p in probs))
    if len({p.merchant for p in probs}) > 1:
        conflicts.append("the readings disagree about whether Merchant's equation is assumed")
    for c in conflicts:
        main.notes.append("CONFLICT between readings - verify against the image: " + c)
    return main, conflicts
