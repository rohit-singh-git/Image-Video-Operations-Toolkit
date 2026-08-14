"""
check_gpu.py — verify that torch and onnxruntime can actually see and use your GPU.

Run this BEFORE face_sort.py / face_cluster.py if faces are being processed
on CPU when you expected GPU. It won't fix anything by itself — it tells you
exactly which piece is misconfigured so you know what to reinstall.

Usage:
    python check_gpu.py
"""

import subprocess
import sys


def check_nvidia_driver():
    print("=== NVIDIA driver / GPU ===")
    try:
        result = subprocess.run(
            ["nvidia-smi"], capture_output=True, text=True, timeout=10
        )
        if result.returncode == 0:
            first_lines = "\n".join(result.stdout.splitlines()[:3])
            print(first_lines)
            print("-> nvidia-smi works: a GPU + driver is visible to the OS.\n")
            return True
        else:
            print("nvidia-smi ran but returned an error:")
            print(result.stderr)
            print("-> Driver or GPU issue at the OS level, not a Python problem.\n")
            return False
    except FileNotFoundError:
        print("nvidia-smi not found on PATH.")
        print("-> Either no NVIDIA GPU, or the driver isn't installed. Nothing in this")
        print("   project can use CUDA until this is fixed at the OS/driver level.\n")
        return False
    except Exception as e:
        print(f"Could not run nvidia-smi: {e}\n")
        return False


def check_torch():
    print("=== PyTorch ===")
    try:
        import torch
    except ImportError:
        print("torch is not installed.")
        print(
            "-> Install it (see README.md's uv/pip instructions for the CUDA build).\n"
        )
        return

    print(f"torch version: {torch.__version__}")
    build_cuda = getattr(torch.version, "cuda", None)
    print(
        f"Built with CUDA support: {build_cuda if build_cuda else 'NO — this is a CPU-only build'}"
    )

    if not build_cuda:
        print(
            "-> This is the #1 cause of 'GPU not used'. A plain `pip install torch` or "
            "`uv add torch` installs the CPU-only wheel by default. You need the CUDA "
            "build instead — see the README's 'Installing GPU-enabled torch' section.\n"
        )
        return

    available = torch.cuda.is_available()
    print(f"torch.cuda.is_available(): {available}")
    if available:
        print(f"GPU detected: {torch.cuda.get_device_name(0)}")
        print("-> torch is correctly set up to use the GPU.\n")
    else:
        print(
            "-> torch WAS built with CUDA support but can't see a GPU right now. "
            "Check that the driver is installed (see the nvidia-smi check above) and "
            "that your installed CUDA build version is compatible with your driver.\n"
        )


def check_onnxruntime():
    print("=== onnxruntime (used by InsightFace for face detection) ===")
    try:
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime is not installed at all.\n")
        return

    print(f"onnxruntime version: {ort.__version__}")
    providers = ort.get_available_providers()
    print(f"Available providers (compiled in): {providers}")

    if "CUDAExecutionProvider" not in providers:
        print(
            "-> CUDAExecutionProvider is NOT available. You likely have plain "
            "`onnxruntime` installed instead of `onnxruntime-gpu`. Only one of the two "
            "can be installed at a time — uninstall onnxruntime and install "
            "onnxruntime-gpu instead. Face detection will silently fall back to CPU, "
            "which is much slower but still works.\n"
        )
        return

    # Being listed as "available" only means it was compiled in — it can still fail
    # to actually load at runtime if the matching CUDA/cuDNN DLLs aren't found. This
    # is the "Error loading ... which depends on cublasLt64_XX.dll which is missing"
    # failure — try actually creating a session with it to catch that for real.
    try:
        model_bytes = _dummy_onnx_model_bytes()
    except ImportError:
        print(
            "(Skipping a deeper runtime-load check — install the optional 'onnx' "
            "package for that: pip install onnx. The provider list above is compiled-in "
            "support only; it doesn't guarantee the CUDA DLLs actually load at runtime.)\n"
        )
        return

    try:
        session = ort.InferenceSession(
            model_bytes, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
        )
        actual_providers = session.get_providers()
        print(f"Providers actually loaded at runtime: {actual_providers}")
        if "CUDAExecutionProvider" in actual_providers:
            print(
                "-> CUDAExecutionProvider loaded successfully: GPU detection will work.\n"
            )
        else:
            print(
                "-> CUDAExecutionProvider is compiled in but failed to load at runtime "
                "and silently fell back to CPU. This usually means the CUDA/cuDNN DLLs "
                "onnxruntime needs (cublasLt64_XX.dll, cudnn64_X.dll, etc.) weren't found. "
                "Check the terminal output above/from your actual run for an 'Error loading "
                "... which depends on X.dll which is missing' line — that tells you which "
                "DLL and which CUDA major version it expects. Common fix: your installed "
                "onnxruntime-gpu version doesn't match your installed CUDA runtime version. "
                "See README.md's GPU setup section for the pinned, matching versions.\n"
            )
    except Exception as e:
        print(f"Could not verify CUDA provider actually loads: {e}\n")


def _dummy_onnx_model_bytes():
    """
    A minimal valid ONNX model (single Identity node) just to instantiate a session with.

    IR version is pinned explicitly to 10: newer `onnx` package versions default to
    generating IR version 13+ models, but older/pinned `onnxruntime` builds (like the
    1.19.2 this project pins for CUDA 12.x compatibility) only support up to IR version
    10. Without pinning this, the check fails with "Unsupported model IR version" —
    a mismatch in the diagnostic tool itself, unrelated to whether your GPU actually works.
    """
    import onnx
    from onnx import helper, TensorProto

    node = helper.make_node("Identity", ["x"], ["y"])
    graph = helper.make_graph(
        [node],
        "dummy",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 10
    return model.SerializeToString()


def main():
    driver_ok = check_nvidia_driver()
    check_torch()
    check_onnxruntime()

    print("=== Summary ===")
    if driver_ok:
        print(
            "If torch and/or onnxruntime above still show no CUDA, the driver is fine —"
        )
        print(
            "it's a Python package issue. Reinstall using the exact commands in README.md."
        )
    else:
        print(
            "Fix the driver/GPU visibility first; the Python packages can't do anything"
        )
        print("about it until nvidia-smi itself works.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nCancelled.")
