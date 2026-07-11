from pathlib import Path
import os
import platform
import sys


ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
TABCF_ROOT = REPO_ROOT / "TABCF"
GLANCE_SRC = ROOT / "src"

for path in [ROOT, GLANCE_SRC, TABCF_ROOT]:
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def print_import(name):
    try:
        module = __import__(name)
        print(f"{name}: OK ({getattr(module, '__version__', 'unknown')})")
    except Exception as exc:
        print(f"{name}: FAILED ({exc})")


def main():
    print(f"Python: {sys.version}")
    print(f"OS: {platform.platform()}")
    print(f"CWD: {Path.cwd()}")
    print(f"GLANCE root: {ROOT}")
    print(f"TABCF root: {TABCF_ROOT}")

    for name in ["torch", "numpy", "pandas", "sklearn"]:
        print_import(name)

    try:
        import torch
        print(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"CUDA device: {torch.cuda.get_device_name(0)}")
    except Exception as exc:
        print(f"CUDA check failed: {exc}")

    try:
        import glance
        print(f"GLANCE import: OK ({glance.__file__})")
    except Exception as exc:
        print(f"GLANCE import: FAILED ({exc})")

    old_cwd = Path.cwd()
    try:
        os.chdir(TABCF_ROOT)
        import tabcf
        print(f"TABCF import: OK ({tabcf.__file__})")
    except Exception as exc:
        print(f"TABCF import: FAILED ({exc})")
    finally:
        os.chdir(old_cwd)

    adult_files = [
        TABCF_ROOT / "data/adult/train.csv",
        TABCF_ROOT / "data/adult/test.csv",
        TABCF_ROOT / "data/adult/info.json",
        TABCF_ROOT / "data/adult/black_box_mlp_hidden_16.pkl",
    ]
    for file in adult_files:
        print(f"{file}: {'FOUND' if file.exists() else 'MISSING'}")

    out = ROOT / "outputs" / "_environment_write_test"
    try:
        out.mkdir(parents=True, exist_ok=True)
        (out / "ok.txt").write_text("ok\n")
        print(f"Output directory write: OK ({out})")
    except Exception as exc:
        print(f"Output directory write: FAILED ({exc})")


if __name__ == "__main__":
    main()
