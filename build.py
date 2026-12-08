"""Build a standalone app (no Python needed on the target machine).
   Windows -> dist/MerchantSolver.exe     macOS -> dist/MerchantSolver.app      (Linux -> dist/MerchantSolver)
   Usage:  pip install pyinstaller pillow   then   python build.py
   Build on the OS you want to run on (or use the GitHub Actions workflow, which builds both)."""
import platform, subprocess, sys
args = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--name", "MerchantSolver", "--windowed"]
if platform.system() != "Darwin":
    args.append("--onefile")                 # macOS: a folder-based .app starts faster and avoids Gatekeeper quirks
args.append("app.py")
sys.exit(subprocess.call(args))
