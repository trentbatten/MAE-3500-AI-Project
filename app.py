"""
Merchant's Circle Solver - desktop app (Windows / macOS / Linux).

    python app.py                       open the GUI
    python app.py --image problem.png   read a screenshot and print the solution (no GUI)
    python app.py --spec problem.txt    solve typed givens (works offline, no API key)
    python app.py --sample 1            run a built-in sample (offline)

Workflow in the GUI:  paste/open screenshot -> "1. Read with AI" -> check/edit the givens -> "2. Solve".
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import threading

import merchant_core as mc
import vision

CONFIG = os.path.join(os.path.expanduser("~"), ".merchant_solver.json")

SAMPLES = [
    ("US units, forces + chip thickness",
     "t0 = 0.020 in\ntc = 0.045 in\nalpha = 10 deg\nw = 0.25 in\nV = 200 ft/min\nFc = 175 lbf\nFt = 105 lbf\n"
     "find: phi, mu, tau, Pc\nmerchant_equation: no\nunits: US"),
    ("SI, Merchant's equation assumed",
     "alpha = 15 deg\nmu = 0.65\nt0 = 0.25 mm\nw = 3 mm\nV = 2 m/s\nFc = 1200 N\n"
     "find: phi, tc, Ft, tau, Pc\nmerchant_equation: yes\nunits: SI"),
    ("SI, force circle only",
     "alpha = 0 deg\nphi = 30 deg\nFc = 1000 N\nFt = 500 N\nfind: Fs, Fn, F, N, mu, R\nmerchant_equation: no\nunits: SI"),
]


def load_cfg():
    try:
        with open(CONFIG) as f:
            return json.load(f)
    except Exception:
        return {}


def save_cfg(c):
    try:
        with open(CONFIG, "w") as f:
            json.dump(c, f)
    except Exception:
        pass


def solve_text(spec_text: str, problem_text: str = "") -> str:
    p = mc.parse_spec(spec_text, problem_text)
    sol, lines = mc.solve_problem(p)
    return mc.render(p, sol, lines)


# ----------------------------------------------------------------------------- GUI
def run_gui():
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox, scrolledtext
    from PIL import Image, ImageTk, ImageGrab

    class App(tk.Tk):
        def __init__(s):
            super().__init__()
            s.title("Merchant's Circle Solver  -  AI vision + deterministic solver")
            s.geometry("1320x860")
            s.cfg, s.img, s.photo, s.problem_text, s.sample_i = load_cfg(), None, None, "", 0
            top = ttk.Frame(s); top.pack(fill="x", padx=8, pady=6)
            ttk.Label(top, text="API key:").pack(side="left")
            s.key = tk.StringVar(value=s.cfg.get("api_key") or os.environ.get("ANTHROPIC_API_KEY", ""))
            ttk.Entry(top, textvariable=s.key, show="•", width=32).pack(side="left", padx=4)
            ttk.Label(top, text="Model:").pack(side="left", padx=(10, 0))
            s.model = tk.StringVar(value=s.cfg.get("model", vision.DEFAULT_MODEL))
            ttk.Entry(top, textvariable=s.model, width=18).pack(side="left", padx=4)
            s.double = tk.BooleanVar(value=True)
            ttk.Checkbutton(top, text="Double-read (flags misreads)", variable=s.double).pack(side="left", padx=10)
            s.auto = tk.BooleanVar(value=True)
            ttk.Checkbutton(top, text="Auto-solve after reading", variable=s.auto).pack(side="left")

            pw = ttk.PanedWindow(s, orient="horizontal"); pw.pack(fill="both", expand=True, padx=8, pady=4)
            left, right = ttk.Frame(pw), ttk.Frame(pw)
            pw.add(left, weight=2); pw.add(right, weight=3)

            bar = ttk.Frame(left); bar.pack(fill="x")
            ttk.Button(bar, text="Open image…", command=s.open_img).pack(side="left")
            ttk.Button(bar, text="Paste screenshot (Ctrl/Cmd+V)", command=s.paste).pack(side="left", padx=4)
            ttk.Button(bar, text="Clear", command=s.clear).pack(side="left")
            s.view = ttk.Label(left, text="Take a screenshot (Win+Shift+S / Cmd+Shift+4, hold Ctrl on mac),\n"
                                          "then press Ctrl+V here - or use Open image…", anchor="center", relief="sunken")
            s.view.pack(fill="both", expand=True, pady=6)

            ttk.Label(right, text="Problem as understood by the AI  (editable - fix anything wrong, then Solve)").pack(anchor="w")
            s.spec = scrolledtext.ScrolledText(right, height=13, font=("Consolas" if os.name == "nt" else "Menlo", 11))
            s.spec.pack(fill="x")
            row = ttk.Frame(right); row.pack(fill="x", pady=5)
            s.b_read = ttk.Button(row, text="1. Read image with AI", command=s.read_ai); s.b_read.pack(side="left")
            ttk.Button(row, text="2. Solve", command=s.solve).pack(side="left", padx=4)
            ttk.Button(row, text="Load sample (offline)", command=s.sample).pack(side="left")
            ttk.Button(row, text="Save solution…", command=s.save).pack(side="right")
            ttk.Label(right, text="Solution and calculation procedure").pack(anchor="w")
            s.out = scrolledtext.ScrolledText(right, font=("Consolas" if os.name == "nt" else "Menlo", 11), wrap="word")
            s.out.pack(fill="both", expand=True)
            for tag, kw in (("h", dict(font=("Segoe UI", 12, "bold"), foreground="#0b5394")), ("ok", dict(foreground="#1b7f3b")),
                            ("warn", dict(foreground="#b26a00")), ("bad", dict(foreground="#c0392b")),
                            ("ans", dict(font=("Segoe UI", 12, "bold")))):
                s.out.tag_configure(tag, **kw)
            s.status = tk.StringVar(value="Ready.")
            ttk.Label(s, textvariable=s.status, relief="sunken", anchor="w").pack(fill="x", side="bottom")
            s.bind_all("<Control-v>", s.paste_quiet); s.bind_all("<Command-v>", s.paste_quiet)
            s.protocol("WM_DELETE_WINDOW", s.quit_app)

        # --- image handling
        def set_image(s, im):
            s.img = im.convert("RGB")
            t = s.img.copy(); t.thumbnail((620, 700))
            s.photo = ImageTk.PhotoImage(t)
            s.view.configure(image=s.photo, text="")
            s.status.set(f"Image loaded ({s.img.width}×{s.img.height}). Press '1. Read image with AI'.")

        def open_img(s):
            f = filedialog.askopenfilename(filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.gif *.webp")])
            if f:
                s.set_image(Image.open(f))

        def paste(s):
            if not s.paste_quiet():
                messagebox.showinfo("Paste", "The clipboard does not contain an image.")

        def paste_quiet(s, _e=None):
            try:
                im = ImageGrab.grabclipboard()
            except Exception:
                return False
            if isinstance(im, list) and im:
                try:
                    im = Image.open(im[0])
                except Exception:
                    return False
            if isinstance(im, Image.Image):
                s.set_image(im)
                return True
            return False

        def clear(s):
            s.img = None; s.view.configure(image="", text="(no image)"); s.spec.delete("1.0", "end"); s.out.delete("1.0", "end")

        # --- AI reading
        def read_ai(s):
            if s.img is None:
                return messagebox.showinfo("Read", "Load or paste an image first.")
            s.b_read.state(["disabled"]); s.status.set("Reading the image with the AI… (5-20 s)")
            key, model, votes = s.key.get().strip(), s.model.get().strip(), 2 if s.double.get() else 1
            save_cfg({"api_key": key, "model": model})

            def work():
                try:
                    p, conflicts = vision.extract(s.img, key, model, votes)
                    s.after(0, lambda: s.got_problem(p, conflicts))
                except Exception as e:
                    s.after(0, lambda: s.failed(e))
            threading.Thread(target=work, daemon=True).start()

        def got_problem(s, p, conflicts):
            s.b_read.state(["!disabled"])
            s.problem_text = p.text
            s.spec.delete("1.0", "end"); s.spec.insert("1.0", p.to_spec())
            if conflicts:
                s.status.set(f"⚠ The two readings disagree on {len(conflicts)} item(s) - check the editor notes against the image.")
                messagebox.showwarning("Readings disagree", "\n".join(conflicts) + "\n\nVerify these against the screenshot, edit if needed, then press Solve.")
            else:
                s.status.set("Read OK (both passes agree). Check the givens, then Solve.")
            if s.auto.get():
                s.solve()

        def failed(s, e):
            s.b_read.state(["!disabled"]); s.status.set("Error."); messagebox.showerror("Error", str(e))

        # --- solving
        def solve(s):
            try:
                text = solve_text(s.spec.get("1.0", "end"), s.problem_text)
            except (mc.SpecError, ValueError) as e:
                s.status.set("Input error."); return messagebox.showerror("Cannot solve", str(e))
            s.out.delete("1.0", "end")
            section = ""
            for line in text.splitlines():
                if line.startswith("## "):
                    section = line[3:]; s.out.insert("end", section + "\n", "h"); continue
                if "✘" in line:
                    tag = "bad"
                elif line.lstrip().startswith(("⚠", "ℹ")):
                    tag = "warn"
                elif line.startswith("✔"):
                    tag = "ok"
                elif section == "FINAL ANSWER" and line.startswith("   "):
                    tag = "ans"
                else:
                    tag = None
                s.out.insert("end", line + "\n", tag or ())
            s.status.set("Solved.")

        def sample(s):
            name, spec = SAMPLES[s.sample_i % len(SAMPLES)]; s.sample_i += 1
            s.problem_text = f"(built-in sample: {name})"
            s.spec.delete("1.0", "end"); s.spec.insert("1.0", spec); s.solve()

        def save(s):
            f = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=[("Text", "*.txt")])
            if f:
                with open(f, "w", encoding="utf-8") as fh:
                    fh.write(s.out.get("1.0", "end"))

        def quit_app(s):
            save_cfg({"api_key": s.key.get().strip(), "model": s.model.get().strip()}); s.destroy()

    App().mainloop()


# ----------------------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description="Merchant's circle solver")
    ap.add_argument("--image"); ap.add_argument("--spec"); ap.add_argument("--sample", type=int)
    ap.add_argument("--key", default=os.environ.get("ANTHROPIC_API_KEY") or load_cfg().get("api_key", ""))
    ap.add_argument("--model", default=load_cfg().get("model", vision.DEFAULT_MODEL))
    ap.add_argument("--votes", type=int, default=2)
    a = ap.parse_args(argv)
    if a.sample:
        print(solve_text(SAMPLES[(a.sample - 1) % len(SAMPLES)][1]))
    elif a.spec:
        print(solve_text(open(a.spec, encoding="utf-8").read()))
    elif a.image:
        from PIL import Image
        p, conflicts = vision.extract(Image.open(a.image), a.key, a.model, a.votes)
        for c in conflicts:
            print("CONFLICT:", c, file=sys.stderr)
        sol, lines = mc.solve_problem(p)
        print(mc.render(p, sol, lines))
    else:
        run_gui()


if __name__ == "__main__":
    main()
