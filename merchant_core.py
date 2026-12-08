"""
merchant_core.py - Merchant's-circle (orthogonal metal cutting) solver.

Design: the vision model only READS the problem. All mathematics happens here,
deterministically, as a forward-chaining engine over a base of Merchant-circle
relations. Every derived number carries the rule that produced it, so the full
calculation procedure is printed, and every redundant relation that can also be
evaluated is used as an independent consistency check.

Pure standard library (no third-party dependencies).
Internal units: mm, N, m/s, deg, MPa (=N/mm2), W, mm2, mm3/s, rpm.
"""
from __future__ import annotations
import math
import re
from dataclasses import dataclass, field

# --------------------------------------------------------------------------
# Variables: name -> (kind, symbol, description)
# --------------------------------------------------------------------------
VARS = {
    't0': ('len', 't₀', 'uncut chip thickness (= feed in orthogonal turning)'),
    'tc': ('len', 't_c', 'chip thickness'),
    'w': ('len', 'w', 'width of cut (= depth of cut in orthogonal turning)'),
    'D': ('len', 'D', 'workpiece diameter (turning)'),
    'r': ('none', 'r', 'chip thickness (cutting) ratio t₀/t_c'),
    'zeta': ('none', 'ζ', 'chip compression ratio t_c/t₀'),
    'alpha': ('ang', 'α', 'rake angle'),
    'phi': ('ang', 'φ', 'shear angle'),
    'beta': ('ang', 'β', 'friction angle'),
    'mu': ('none', 'μ', 'coefficient of friction (tool-chip), μ = tan β'),
    'gamma': ('none', 'γ', 'shear strain'),
    'V': ('spd', 'V', 'cutting speed'),
    'Vc': ('spd', 'V_c', 'chip velocity'),
    'Vs': ('spd', 'V_s', 'shear velocity'),
    'rpm': ('rpm', 'n', 'spindle speed'),
    'Fc': ('frc', 'F_c', 'cutting force'),
    'Ft': ('frc', 'F_t', 'thrust force'),
    'F': ('frc', 'F', 'friction force on rake face'),
    'N': ('frc', 'N', 'normal force on rake face'),
    'Fs': ('frc', 'F_s', 'shear force on shear plane'),
    'Fn': ('frc', 'F_n', 'normal force on shear plane'),
    'R': ('frc', 'R', 'resultant force'),
    'As': ('area', 'A_s', 'shear plane area'),
    'tau': ('str', 'τ', 'shear stress on shear plane'),
    'sigma': ('str', 'σ_n', 'normal stress on shear plane'),
    'Pc': ('pow', 'P_c', 'cutting power'),
    'Pf': ('pow', 'P_f', 'friction power (tool-chip)'),
    'Ps': ('pow', 'P_s', 'shear power'),
    'MRR': ('mrr', 'MRR', 'material removal rate'),
    'u': ('str', 'u', 'specific cutting energy, F_c/(t₀·w)'),
}

GREEK = {'α': 'alpha', 'φ': 'phi', 'β': 'beta', 'μ': 'mu', 'γ': 'gamma',
         'τ': 'tau', 'σ': 'sigma', 'ζ': 'zeta', 'ϕ': 'phi'}
ALIASES = {'feed': 't0', 'depth': 'w', 'doc': 'w', 'power': 'Pc', 'sigman': 'sigma'}


def canon_name(s: str) -> str | None:
    s = s.strip().replace('_', '').replace('₀', '0')
    s = GREEK.get(s, s)
    if s in VARS:
        return s
    if s.lower() in ALIASES:
        return ALIASES[s.lower()]
    hits = [k for k in VARS if k.lower() == s.lower()]
    return hits[0] if len(hits) == 1 else None


# --------------------------------------------------------------------------
# Units
# --------------------------------------------------------------------------
_UNITS = {
    'len': {'mm': 1, 'cm': 10, 'm': 1000, 'um': 1e-3, 'in': 25.4, 'ft': 304.8, 'mil': 0.0254, 'thou': 0.0254},
    'ang': {'deg': 1, 'rad': 180 / math.pi},
    'spd': {'m/s': 1, 'm/min': 1 / 60, 'mm/s': 1e-3, 'mm/min': 1 / 60000, 'ft/min': 0.3048 / 60,
            'ft/s': 0.3048, 'in/s': 0.0254, 'in/min': 0.0254 / 60, 'km/h': 1 / 3.6, 'mph': 0.44704},
    'frc': {'n': 1, 'kn': 1000, 'lbf': 4.4482216153, 'kgf': 9.80665},
    'area': {'mm2': 1, 'cm2': 100, 'm2': 1e6, 'in2': 645.16},
    'str': {'mpa': 1, 'n/mm2': 1, 'pa': 1e-6, 'kpa': 1e-3, 'gpa': 1000, 'psi': 0.006894757,
            'ksi': 6.894757, 'j/cm3': 1, 'j/mm3': 1000, 'n-m/mm3': 1000, 'w-s/mm3': 1000,
            'hp-min/in3': 2730.29},
    'pow': {'w': 1, 'kw': 1000, 'hp': 745.69987, 'j/s': 1, 'ft-lbf/min': 0.022597},
    'mrr': {'mm3/s': 1, 'mm3/min': 1 / 60, 'cm3/min': 1000 / 60, 'in3/min': 16387.064 / 60,
            'in3/s': 16387.064, 'm3/s': 1e9},
    'rpm': {'rpm': 1, 'rev/min': 1, 'rev/s': 60, 'rad/s': 60 / (2 * math.pi)},
    'none': {'': 1, '-': 1, '%': 0.01},
}
_SYN = {'degrees': 'deg', 'degree': 'deg', 'deg.': 'deg', '°': 'deg', 'inch': 'in', 'inches': 'in',
        '"': 'in', 'millimeters': 'mm', 'millimeter': 'mm', 'newtons': 'n', 'newton': 'n',
        'pounds': 'lbf', 'lb': 'lbf', 'lbs': 'lbf', 'feet': 'ft', 'foot': 'ft', 'radians': 'rad',
        'sfm': 'ft/min', 'fpm': 'ft/min', 'µm': 'um', 'micron': 'um', 'microns': 'um',
        'ft-lb/min': 'ft-lbf/min', 'rev/min.': 'rpm', 'r/min': 'rpm', 'hp.': 'hp'}
CANON_UNIT = {'len': 'mm', 'ang': '°', 'spd': 'm/s', 'frc': 'N', 'area': 'mm²', 'str': 'MPa',
              'pow': 'W', 'mrr': 'mm³/s', 'rpm': 'rpm', 'none': ''}
DISPLAY = {
    'SI': {'len': ('mm', 1.0), 'ang': ('°', 1.0), 'spd': ('m/min', 1 / 60), 'frc': ('N', 1.0),
           'area': ('mm²', 1.0), 'str': ('MPa', 1.0), 'pow': ('W', 1.0), 'mrr': ('mm³/s', 1.0),
           'rpm': ('rpm', 1.0), 'none': ('', 1.0)},
    'US': {'len': ('in', 25.4), 'ang': ('°', 1.0), 'spd': ('ft/min', 0.3048 / 60), 'frc': ('lbf', 4.4482216153),
           'area': ('in²', 645.16), 'str': ('psi', 0.006894757), 'pow': ('hp', 745.69987),
           'mrr': ('in³/min', 16387.064 / 60), 'rpm': ('rpm', 1.0), 'none': ('', 1.0)},
}


def _norm_unit(u: str) -> str:
    u = (u or '').strip().lower()
    for a, b in (('²', '2'), ('³', '3'), ('·', '-'), ('⋅', '-'), ('×', '-'), ('*', '-'), (' ', ''), ('^', '')):
        u = u.replace(a, b)
    return _SYN.get(u, u)


def to_canonical(name: str, value: float, unit: str):
    """Return (canonical_value, note). Raises ValueError for an unknown/mismatched unit."""
    kind = VARS[name][0]
    key = _norm_unit(unit)
    if key == '' and kind != 'none':
        return float(value), f"no unit given for {name}; assumed {CANON_UNIT[kind]}"
    if key in _UNITS[kind]:
        return float(value) * _UNITS[kind][key], ''
    raise ValueError(f"unit '{unit}' is not valid for {name} ({VARS[name][2]})")


def show(name: str, val: float, system: str = 'SI'):
    unit, f = DISPLAY[system][VARS[name][0]]
    return f"{val / f:.5g}", unit


# --------------------------------------------------------------------------
# Rule base (single source of truth: the expression string is both displayed
# AND evaluated, so the printed procedure can never differ from the math).
# Flags: 'A' = assumption (Merchant's equation), 'N' = not used as a cross-check
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Rule:
    out: str
    expr: str
    label: str
    assume: bool = False
    check: bool = True
    ins: tuple = field(init=False)

    def __post_init__(self):
        toks = {t for t in re.findall(r'[A-Za-z_]\w*', self.expr) if t in VARS}
        object.__setattr__(self, 'ins', tuple(sorted(toks)))


def _r(out, expr, label, flags=''):
    return Rule(out, expr, label, 'A' in flags, 'N' not in flags)


RULES = [
    # chip geometry
    _r('r', 't0/tc', 'Chip thickness ratio'),
    _r('r', '1/zeta', 'Chip thickness ratio from compression ratio'),
    _r('r', 'Vc/V', 'Chip thickness ratio from velocity ratio (continuity)'),
    _r('r', 'sin(phi)/cos(phi-alpha)', 'Chip thickness ratio from shear-plane geometry'),
    _r('zeta', '1/r', 'Chip compression ratio'),
    _r('t0', 'r*tc', 'Uncut chip thickness'),
    _r('tc', 't0/r', 'Chip thickness'),
    _r('phi', 'atan2(r*cos(alpha), 1 - r*sin(alpha))', 'Shear angle from r and α'),
    _r('alpha', 'phi - acos(sin(phi)/r)', 'Rake angle from r and φ (branch φ ≥ α)', 'N'),
    _r('phi', 'asin(t0*w/As)', 'Shear angle from shear-plane area'),
    _r('gamma', 'cot(phi) + tan(phi-alpha)', 'Shear strain'),
    # friction
    _r('beta', 'atan(mu)', 'Friction angle from μ'),
    _r('mu', 'tan(beta)', 'Coefficient of friction from β'),
    _r('mu', 'F/N', 'Coefficient of friction from F and N'),
    _r('F', 'mu*N', 'Friction force from μ and N'),
    _r('N', 'F/mu', 'Normal force from F and μ'),
    # Merchant circle: tool-face components
    _r('F', 'Fc*sin(alpha) + Ft*cos(alpha)', 'Friction force on rake face'),
    _r('N', 'Fc*cos(alpha) - Ft*sin(alpha)', 'Normal force on rake face'),
    _r('Fc', 'F*sin(alpha) + N*cos(alpha)', 'Cutting force from F and N'),
    _r('Ft', 'F*cos(alpha) - N*sin(alpha)', 'Thrust force from F and N'),
    # shear-plane components
    _r('Fs', 'Fc*cos(phi) - Ft*sin(phi)', 'Shear force'),
    _r('Fn', 'Fc*sin(phi) + Ft*cos(phi)', 'Normal force on shear plane'),
    _r('Fc', 'Fs*cos(phi) + Fn*sin(phi)', 'Cutting force from Fs and Fn'),
    _r('Ft', 'Fn*cos(phi) - Fs*sin(phi)', 'Thrust force from Fs and Fn'),
    # resultant
    _r('R', 'hypot(Fc, Ft)', 'Resultant force from Fc, Ft'),
    _r('R', 'hypot(F, N)', 'Resultant force from F, N'),
    _r('R', 'hypot(Fs, Fn)', 'Resultant force from Fs, Fn'),
    _r('R', 'Fc/cos(beta-alpha)', 'Resultant from Fc, β, α'),
    _r('R', 'Ft/sin(beta-alpha)', 'Resultant from Ft, β, α'),
    _r('R', 'Fs/cos(phi+beta-alpha)', 'Resultant from Fs, φ, β, α'),
    _r('R', 'Fn/sin(phi+beta-alpha)', 'Resultant from Fn, φ, β, α'),
    _r('R', 'F/sin(beta)', 'Resultant from F and β'),
    _r('R', 'N/cos(beta)', 'Resultant from N and β'),
    _r('Fc', 'R*cos(beta-alpha)', 'Cutting force from R'),
    _r('Ft', 'R*sin(beta-alpha)', 'Thrust force from R'),
    _r('Fs', 'R*cos(phi+beta-alpha)', 'Shear force from R'),
    _r('Fn', 'R*sin(phi+beta-alpha)', 'Normal force on shear plane from R'),
    _r('F', 'R*sin(beta)', 'Friction force from R'),
    _r('N', 'R*cos(beta)', 'Normal force from R'),
    # velocities
    _r('Vc', 'V*r', 'Chip velocity'),
    _r('V', 'Vc/r', 'Cutting speed from chip velocity'),
    _r('Vs', 'V*cos(alpha)/cos(phi-alpha)', 'Shear velocity'),
    _r('V', 'Vs*cos(phi-alpha)/cos(alpha)', 'Cutting speed from shear velocity'),
    _r('Vc', 'Vs*sin(phi)/cos(alpha)', 'Chip velocity from shear velocity'),
    _r('V', 'pi*D*rpm/60000', 'Cutting speed from D and spindle speed'),
    _r('rpm', 'V*60000/(pi*D)', 'Spindle speed'),
    _r('D', 'V*60000/(pi*rpm)', 'Workpiece diameter'),
    # stresses
    _r('As', 't0*w/sin(phi)', 'Shear plane area'),
    _r('tau', 'Fs/As', 'Shear stress'),
    _r('Fs', 'tau*As', 'Shear force from τ'),
    _r('As', 'Fs/tau', 'Shear plane area from Fs and τ'),
    _r('sigma', 'Fn/As', 'Normal stress on shear plane'),
    # power & energy
    _r('MRR', 'V*1000*t0*w', 'Material removal rate'),
    _r('V', 'MRR/(1000*t0*w)', 'Cutting speed from MRR'),
    _r('w', 'MRR/(1000*V*t0)', 'Width of cut from MRR'),
    _r('Pc', 'Fc*V', 'Cutting power'),
    _r('Fc', 'Pc/V', 'Cutting force from power'),
    _r('V', 'Pc/Fc', 'Cutting speed from power'),
    _r('Pf', 'F*Vc', 'Friction power'),
    _r('Ps', 'Fs*Vs', 'Shear power'),
    _r('u', 'Fc/(t0*w)', 'Specific cutting energy'),
    _r('Fc', 'u*t0*w', 'Cutting force from specific energy'),
    # Merchant's equation (assumption: only used if the problem says so)
    _r('phi', '45 + alpha/2 - beta/2', "Shear angle from Merchant's equation", 'A'),
    _r('beta', '90 + alpha - 2*phi', "Friction angle from Merchant's equation", 'A'),
    _r('alpha', '2*phi + beta - 90', "Rake angle from Merchant's equation", 'A'),
]


def _env():
    d, g = math.radians, math.degrees
    return dict(sin=lambda x: math.sin(d(x)), cos=lambda x: math.cos(d(x)), tan=lambda x: math.tan(d(x)),
                cot=lambda x: 1 / math.tan(d(x)), atan=lambda x: g(math.atan(x)),
                acos=lambda x: g(math.acos(x)), asin=lambda x: g(math.asin(x)),
                atan2=lambda y, x: g(math.atan2(y, x)), sqrt=math.sqrt, hypot=math.hypot, pi=math.pi)


_BASE = _env()


def _ev(expr, known):
    try:
        v = eval(expr, {'__builtins__': {}}, {**_BASE, **known})
    except (ZeroDivisionError, ValueError, OverflowError):
        return None
    return float(v) if isinstance(v, (int, float)) and math.isfinite(v) else None


# --------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------
@dataclass
class Step:
    out: str
    label: str
    expr: str
    value: float
    inputs: dict
    assume: bool = False


@dataclass
class Check:
    desc: str
    computed: float
    reference: float
    err: float

    @property
    def status(self):
        return 'PASS' if self.err <= 0.005 else ('WARN' if self.err <= 0.03 else 'FAIL')


@dataclass
class Solution:
    known: dict
    steps: list
    checks: list
    warnings: list
    info: list
    given_names: set

    @property
    def status(self):
        if not self.checks:
            return 'UNVERIFIED'
        order = {'PASS': 0, 'WARN': 1, 'FAIL': 2}
        return max((c.status for c in self.checks), key=order.get)


def _relerr(a, b):
    return abs(a - b) / max(abs(a), abs(b), 1e-6)


def solve(givens: dict, merchant: bool = False) -> Solution:
    known = dict(givens)
    rules = [r for r in RULES if merchant or not r.assume]
    steps, changed = [], True
    while changed:
        changed = False
        for r in rules:
            if r.out in known or any(i not in known for i in r.ins):
                continue
            v = _ev(r.expr, known)
            if v is None:
                continue
            known[r.out] = v
            steps.append(Step(r.out, r.label, r.expr, v, {i: known[i] for i in r.ins}, r.assume))
            changed = True
    # A cross-check only counts if it is NOT an algebraic inverse of a relation already used:
    # inverses share the exact same set of variables, so skip any relation whose variable set was seen.
    seen = {frozenset(s.inputs) | {s.out} for s in steps}
    checks = []
    for r in rules:
        if r.assume or not r.check or r.out not in known or (r.out, r.expr) in {(s.out, s.expr) for s in steps}:
            continue
        if any(i not in known for i in r.ins):
            continue
        vs = frozenset(r.ins) | {r.out}
        if vs in seen:
            continue
        v = _ev(r.expr, known)
        if v is not None:
            seen.add(vs)
            checks.append(Check(f"{VARS[r.out][1]} via {pretty(r.expr)}", v, known[r.out], _relerr(v, known[r.out])))
    if all(k in known for k in ('Pc', 'Pf', 'Ps')):
        checks.append(Check("Energy balance P_c = P_s + P_f", known['Pf'] + known['Ps'], known['Pc'],
                            _relerr(known['Pf'] + known['Ps'], known['Pc'])))
    warn, info = [], []
    k = known
    if 'r' in k and k['r'] >= 1:
        warn.append("r ≥ 1 means the chip is thinner than the uncut chip - physically unusual; check t₀ and t_c.")
    if 'phi' in k and not 0 < k['phi'] < 90:
        warn.append(f"Shear angle φ = {k['phi']:.2f}° is outside 0-90°.")
    if 'mu' in k and k['mu'] < 0:
        warn.append("Negative friction coefficient - check Fc, Ft and α.")
    if 'Fc' in k and k['Fc'] <= 0:
        warn.append("Cutting force is not positive.")
    if not merchant and all(x in k for x in ('phi', 'alpha', 'beta')):
        pred = 45 + k['alpha'] / 2 - k['beta'] / 2
        info.append(f"For reference, Merchant's equation would predict φ = {pred:.2f}° (this problem has φ = {k['phi']:.2f}°).")
    return Solution(known, steps, checks, warn, info, set(givens))


# --------------------------------------------------------------------------
# Problem spec (editable text form) and rendering
# --------------------------------------------------------------------------
@dataclass
class Problem:
    givens: list = field(default_factory=list)   # (name, value, unit)
    targets: list = field(default_factory=list)
    merchant: bool = False
    system: str = 'SI'
    text: str = ''
    notes: list = field(default_factory=list)

    def to_spec(self) -> str:
        L = ["# Givens - one per line:  name = value unit   (edit freely, then press Solve)"]
        L += [f"{n} = {v:g} {u}".rstrip() for n, v, u in self.givens]
        L += ["", "# What the problem asks for (comma separated names, blank = everything)",
              "find: " + ", ".join(self.targets),
              f"merchant_equation: {'yes' if self.merchant else 'no'}   # yes only if the problem says to use it",
              f"units: {self.system}   # SI or US (units used for the final answer)"]
        L += [f"# note: {x}" for x in self.notes]
        return "\n".join(L)


class SpecError(ValueError):
    pass


_GIVEN = re.compile(r'^([^\s=]+)\s*=\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*(.*)$')


def parse_spec(text: str, problem_text: str = '') -> Problem:
    p = Problem(text=problem_text)
    for i, raw in enumerate(text.splitlines(), 1):
        line = raw.split('#', 1)[0].strip()
        if not line:
            continue
        m = re.match(r'^(find|targets?)\s*[:=]\s*(.*)$', line, re.I)
        if m:
            for t in re.split(r'[,\s;]+', m.group(2).strip()):
                if t:
                    n = canon_name(t)
                    if n is None:
                        raise SpecError(f"line {i}: unknown target '{t}'")
                    p.targets.append(n)
            continue
        m = re.match(r'^merchant\w*\s*[:=]\s*(\w+)', line, re.I)
        if m:
            p.merchant = m.group(1).lower() in ('yes', 'y', 'true', '1', 'on')
            continue
        m = re.match(r'^units?\s*[:=]\s*(\w+)', line, re.I)
        if m:
            p.system = 'US' if m.group(1).upper().startswith('US') else 'SI'
            continue
        m = _GIVEN.match(line)
        if not m:
            raise SpecError(f"line {i}: cannot read '{raw.strip()}' (expected: name = value unit)")
        n = canon_name(m.group(1))
        if n is None:
            raise SpecError(f"line {i}: unknown quantity '{m.group(1)}'")
        p.givens.append((n, float(m.group(2)), m.group(3).strip()))
    return p


def solve_problem(p: Problem):
    """Convert units, run engine. Returns (Solution, given_lines)."""
    canon, lines, seen = {}, [], {}
    for n, v, u in p.givens:
        c, note = to_canonical(n, v, u)
        if n in seen and abs(seen[n] - c) > 1e-9 * max(1, abs(c)):
            raise SpecError(f"{n} is given twice with different values")
        seen[n] = c
        canon[n] = c
        lines.append(f"{VARS[n][1]} = {v:g} {u}".rstrip() + (f"  →  {c:.6g} {CANON_UNIT[VARS[n][0]]}" if abs(c - v) > 1e-12 else '')
                     + (f"   [{note}]" if note else ''))
    return solve(canon, p.merchant), lines


def pretty(expr: str) -> str:
    out = re.sub(r'[A-Za-z_]\w*', lambda m: VARS[m.group(0)][1] if m.group(0) in VARS else m.group(0), expr)
    return out.replace('*', '·')


def _substitute(expr, inputs):
    def rep(m):
        t = m.group(0)
        if t in inputs:
            v = inputs[t]
            return f"({v:.6g})" if v < 0 else f"{v:.6g}"
        return t
    return re.sub(r'[A-Za-z_]\w*', rep, expr).replace('*', '·')


def _fmt(name, val, system):
    n, u = show(name, val, system)
    s = f"{n} {u}".strip()
    if system == 'US':
        n2, u2 = show(name, val, 'SI')
        if (n2, u2) != (n, u):
            s += f"   ({n2} {u2})"
    return s


def render(p: Problem, sol: Solution, given_lines: list) -> str:
    sy, K = p.system, sol.known
    L = ["## PROBLEM AS UNDERSTOOD"]
    if p.text:
        L += [p.text.strip(), ""]
    L += [f"Units for the answer: {sy}  |  Merchant's equation assumed: {'yes' if p.merchant else 'no'}",
          "Givens (internal calculation units: mm, N, m/s, degrees, MPa, W):"]
    L += ["   " + g for g in given_lines]
    L += ["", "## FINAL ANSWER"]
    targets = p.targets or [n for n in VARS if n in K and n not in sol.given_names]
    for t in targets:
        if t in K:
            L.append(f"   {VARS[t][1]}  ({VARS[t][2]})  =  {_fmt(t, K[t], sy)}")
        else:
            hints = []
            for r in RULES:
                if r.out == t and (p.merchant or not r.assume):
                    miss = [i for i in r.ins if i not in K]
                    if 0 < len(miss) <= 2:
                        hints.append(' and '.join(VARS[m][1] for m in miss))
            L.append(f"   {VARS[t][1]}  ({VARS[t][2]})  =  NOT DETERMINABLE from the givens"
                     + (f"  - it would become available if you also knew: {'; or '.join(dict.fromkeys(hints[:4]))}" if hints else ''))
    rest = [n for n in VARS if n in K and n not in targets and n not in sol.given_names]
    if rest:
        L += ["", "Other quantities obtained along the way:"]
        L += [f"   {VARS[n][1]}  ({VARS[n][2]})  =  {_fmt(n, K[n], sy)}" for n in rest]
    L += ["", "## CALCULATION PROCEDURE  (each line: relation → substituted → result, internal units)"]
    for i, s in enumerate(sol.steps, 1):
        u = CANON_UNIT[VARS[s.out][0]]
        L += [f"Step {i}: {s.label}" + ("   [assumption]" if s.assume else ''),
              f"      {VARS[s.out][1]} = {pretty(s.expr)}",
              f"         = {_substitute(s.expr, s.inputs)}",
              f"         = {s.value:.6g} {u}".rstrip()]
    L += ["", "## VALIDATION OF THIS ANSWER"]
    if sol.checks:
        worst = max(c.err for c in sol.checks)
        sym = {'PASS': '✔', 'WARN': '⚠', 'FAIL': '✘'}[sol.status] if sol.status in ('PASS', 'WARN', 'FAIL') else '•'
        L.append(f"{sym} {len(sol.checks)} independent relations re-computed through a different route; "
                 f"largest disagreement {worst * 100:.4g} %  →  {sol.status}")
        bad = [c for c in sol.checks if c.status != 'PASS']
        for c in bad + [c for c in sol.checks if c.status == 'PASS'][:6]:
            s = {'PASS': '✔', 'WARN': '⚠', 'FAIL': '✘'}[c.status]
            L.append(f"   {s} {c.desc}: {c.computed:.6g} vs {c.reference:.6g}  ({c.err * 100:.3g} %)")
        if sol.status in ('WARN', 'FAIL'):
            L.append("   → The givens are not mutually consistent (misread digit? rounded textbook data?). Re-check the values above.")
    else:
        L.append("• No redundant relation was available for a cross-check (the givens were exactly sufficient). "
                 "Re-read the problem text above against the screenshot.")
    L += [f"⚠ {w}" for w in sol.warnings] + [f"ℹ {x}" for x in sol.info]
    return "\n".join(L)
