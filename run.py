import os
import sys
import subprocess
from pathlib import Path


def repo_root() -> Path:
    return Path(__file__).resolve().parent


def ensure_repo_on_path() -> None:
    root = repo_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def usage() -> None:
    cmds = [
        "inference    : run PyTorch inference (defaults wired in)",
        "streamlit    : run Streamlit UI (port/address defaults wired in code)",
        "onnx_infer   : run ONNX inference (if you add ONNX args later)",
        "onnx_export  : run ONNX export (if you add ONNX args later)",
    ]
    print("Usage:")
    print("  python run.py <command>\n")
    print("Commands:")
    for c in cmds:
        print(f"  - {c}")


def main() -> None:
    ensure_repo_on_path()
    root = repo_root()

    if len(sys.argv) < 2:
        usage()
        sys.exit(2)

    cmd = sys.argv[1].strip().lower()

    if cmd == "inference":
        # Delegate to existing CLI but inject defaults so user doesn't need to.
        inference_py = root / "source" / "inference.py"
        default_model = "resnet18"
        default_weight = root / "weights" / "resnet18.pt"
        default_input = root / "assets" / "images"
        default_output = root / "assets" / "results" / "quick_test"

        argv = [
            sys.executable,
            str(inference_py),
            "--model",
            default_model,
            "--weight",
            str(default_weight),
            "--input",
            str(default_input),
            "--output",
            str(default_output),
        ]
        raise SystemExit(subprocess.call(argv))

    if cmd == "streamlit":
        streamlit_app = root / "source" / "streamlit_app.py"
        # server.port/address defaults are set inside the app itself.
        argv = [
            "streamlit",
            "run",
            str(streamlit_app),
        ]
        raise SystemExit(subprocess.call(argv))

    if cmd == "onnx_export":
        onnx_export_py = root / "source" / "onnx_export.py"
        argv = [sys.executable, str(onnx_export_py)]
        raise SystemExit(subprocess.call(argv))

    if cmd == "onnx_infer":
        onnx_infer_py = root / "source" / "onnx_inference.py"
        argv = [sys.executable, str(onnx_infer_py)]
        raise SystemExit(subprocess.call(argv))

    usage()
    sys.exit(2)


if __name__ == "__main__":
    main()

