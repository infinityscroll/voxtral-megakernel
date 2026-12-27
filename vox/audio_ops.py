"""Opt-in four-row encoder primitives. No extension import until Ops() is requested."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sysconfig

from .assets import ROOT, digest, load, require_gpu


def _runtime():
    import torch

    device = require_gpu()
    if torch.__version__.split("+")[0] != "2.15.0" or torch.version.cuda != "13.2":
        raise RuntimeError("audio ops require the pinned torch 2.15.0 / CUDA 13.2 stack")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("initialize audio ops before capture")
    return device, dict(
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        cxx11_abi=int(torch._C._GLIBCXX_USE_CXX11_ABI),
        source_sha256=digest(ROOT / "cuda/audio_ops.cu"),
    )


def _load(directory, expected):
    # Load the exact staged binary, never an identically named module on PATH.
    path = directory.resolve() / ("_vox_audio_ops" + sysconfig.get_config_var("EXT_SUFFIX"))
    manifest = path.with_name("build.json")
    if not path.is_file() or not manifest.is_file():
        raise FileNotFoundError("audio ops not built; run scripts/audio-ops.sh build")
    build = load(manifest)
    for key, value in dict(expected, binary_sha256=digest(path)).items():
        if build.get(key) != value:
            raise RuntimeError(f"audio ops {key} mismatch; rebuild with scripts/audio-ops.sh build")
    spec = spec_from_file_location("_vox_audio_ops", path)
    native = module_from_spec(spec)
    spec.loader.exec_module(native)
    if Path(native.__file__).resolve() != path:
        raise RuntimeError("wrong audio extension loaded; restart the process")
    return native, dict(build, path=str(path))


class Ops:
    """Inference-only BF16 operations on the caller's current PyTorch CUDA stream.

    Construct and warm up before capture. Keep externally owned graph inputs,
    weights and returned tensors alive for replay. There is no KV or other state.
    """

    def __init__(self):
        device, expected = _runtime()
        self._native, self._build = _load(ROOT / ".build/audio-ops", expected)
        self._build["device"] = device
        self.path = self._build["path"]
        self.digest = self._build["binary_sha256"]

    def info(self):
        return dict(self._build)

    def rms(self, x, gain):
        """[1,4,1280] transposed convolution output and [1280] gain; eps=1e-5."""
        return self._native.rms(x, gain)

    def rope(self, q, k, cos, sin):
        """Post-transpose [1,32,4,64] Q/K and contiguous [1,4,64] angle tables."""
        return self._native.rope(q, k, cos, sin)

    def gate(self, gate, up):
        """SiLU(gate) * up, both [1,4,5120] contiguous; no linear projection."""
        return self._native.gate(gate, up)
