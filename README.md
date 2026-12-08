# Merchant's Circle Solver  (AI project)

Drop in a screenshot of a Merchant's-analysis (orthogonal cutting) problem → get the final answers **and** the
step-by-step calculation procedure, with a built-in validation panel.

## Quick start (any laptop, 2 minutes)
1. Install Python 3.10+ and run `pip install -r requirements.txt`
2. Run `python app.py`  (Windows: double-click `run_windows.bat`; macOS: `run_mac.command`)
3. Paste your Anthropic API key at the top (saved locally in `~/.merchant_solver.json`).
4. Take a screenshot → **Ctrl/Cmd+V** in the app → **1. Read image with AI** → check the givens → **2. Solve**.

No internet on demo day? Type the givens in the editor (or press *Load sample*) – the solver is fully offline.

## Standalone app (no Python on the target machine)
`pip install pyinstaller pillow && python build.py` → `dist/MerchantSolver.exe` (Windows) or `.app` (macOS).
Or push to GitHub: `.github/workflows/build.yml` builds both and attaches them as downloadable artifacts.

## How it works (the "out of the box" part)
The AI **only reads**; it never does the maths.
```
screenshot ──► Claude vision (2 independent reads, forced JSON tool-call) ──► editable givens
                     │ disagreement between reads is flagged                      │
                     ▼                                                            ▼
              human check (10 s)  ──────────►  deterministic solver: ~70 Merchant-circle relations,
                                               forward chaining from WHATEVER is given, units converted,
                                               every step printed (formula → substituted → result),
                                               redundant relations re-computed as built-in cross-checks
```
So an arithmetic hallucination is impossible, and a misread digit is caught by (1) the double read,
(2) the editable table, (3) the consistency checks that fail when givens contradict each other.

## Validate it yourself
```
python tests/test_core.py              # 16 unit tests
python tests/test_core.py --table 5000 # 33 given-sets x 5000 random cases vs an independent forward model
python tests/mutation_test.py          # injects bugs into every rule; the suite must catch all of them
python samples/make_samples.py         # makes 3 screenshots + expected.json for a live dry run of the vision step
python app.py --image samples/problem1.png   # CLI: read + solve + print
```

## Files
`merchant_core.py` solver · `vision.py` screenshot→problem · `app.py` GUI + CLI · `tests/` validation · `samples/` demo inputs
