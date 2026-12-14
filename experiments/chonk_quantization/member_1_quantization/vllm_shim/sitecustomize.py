"""Member 1 smoke-test shim for the pinned vLLM 0.28.0+apertus2 build.

Enable it only by putting this directory first on PYTHONPATH. It does two things:

1. **FP8 weight-only bug fix (always on).** CompressedTensors.get_scheme computes
   ``is_static_input_scheme = input_quant and not input_quant.dynamic``. For
   weight-only FP8 (``input_activations: null``) that is ``None``, and
   CompressedTensorsW8A16Fp8.process_weights_after_loading then fails
   ``assert self.is_static_input_scheme is False`` for block strategy. The flag
   is coerced to ``bool``.

2. **Dequantize-on-load adapter (only when CHONK_DEQUANT_MAP is set).** For groups
   the pinned model cannot load quantized (router, independent routed-expert
   W13/W2, KDA), the variant is served from a runtime view whose config has no
   ``quantization_config``. Every checkpoint weight iterator is wrapped so that the
   tensors listed in the map (``{"tensors": {base: {"format", "shape"}}}``) are
   decoded to BF16 in their source shape before the model sees them. This is the
   same arithmetic as a weight-only kernel (activations stay BF16), but it gives
   no memory or speed benefit.
"""

import importlib.abc
import importlib.machinery
import json
import os
import sys

_FP8_MODULE = "vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a16_fp8"
_LOADER_MODULE = "vllm.model_executor.model_loader.default_loader"
_WEIGHT_UTILS = "vllm.model_executor.model_loader.weight_utils"
_HERE = os.path.dirname(os.path.abspath(__file__))


def _log(message):
    print(f"[member1-shim] {message}", file=sys.stderr, flush=True)


def _patch_fp8(module):
    cls = module.CompressedTensorsW8A16Fp8
    original = cls.__init__

    def __init__(self, weight_quant, is_static_input_scheme):
        original(self, weight_quant, bool(is_static_input_scheme))

    cls.__init__ = __init__
    _log("W8A16Fp8 is_static_input_scheme coerced to bool")


def _dequantizing(iterator_fn, tensors):
    import torch

    sys.path.insert(0, _HERE)
    import member1_dequant as dq

    needed = {"fp8": {"weight", "weight_scale"}, "fp4": {"weight_packed", "weight_scale"}}

    def wrapped(*args, **kwargs):
        pending = {}
        decoded = 0
        for name, tensor in iterator_fn(*args, **kwargs):
            base, _, part = name.rpartition(".")
            spec = tensors.get(base)
            if spec is None or part not in needed[spec["format"]]:
                yield name, tensor
                continue
            parts = pending.setdefault(base, {})
            parts[part] = tensor
            if needed[spec["format"]] <= parts.keys():
                del pending[base]
                device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else None
                moved = {k: v.to(device) if device is not None else v for k, v in parts.items()}
                if spec["format"] == "fp8":
                    weight = dq.dequantize_fp8(moved["weight"], moved["weight_scale"], spec["shape"])
                else:
                    weight = dq.dequantize_mxfp4(moved["weight_packed"], moved["weight_scale"], spec["shape"])
                decoded += 1
                yield f"{base}.weight", weight
        if pending:
            raise RuntimeError(f"[member1-shim] incomplete quantized tensors: {sorted(pending)[:5]}")
        _log(f"dequantized {decoded} tensors in {iterator_fn.__name__}")

    wrapped.__name__ = iterator_fn.__name__
    wrapped.__member1_wrapped__ = True
    return wrapped


def _patch_loader(loader_module):
    path = os.environ.get("CHONK_DEQUANT_MAP")
    if not path:
        return
    with open(path, encoding="utf-8") as handle:
        tensors = json.load(handle)["tensors"]
    weight_utils = sys.modules[_WEIGHT_UTILS]
    replaced = {}
    for module in (weight_utils, loader_module):
        for attr, value in list(vars(module).items()):
            if attr.endswith("_weights_iterator") and callable(value) and not getattr(value, "__member1_wrapped__", False):
                original = getattr(weight_utils, attr, value)
                if attr not in replaced:
                    replaced[attr] = _dequantizing(original, tensors)
                setattr(module, attr, replaced[attr])
    _log(f"dequantize-on-load active for {len(tensors)} tensors; wrapped {sorted(replaced)}")


_PATCHES = {_FP8_MODULE: _patch_fp8, _LOADER_MODULE: _patch_loader}


class _Loader(importlib.abc.Loader):
    def __init__(self, inner, patch):
        self.inner = inner
        self.patch = patch

    def create_module(self, spec):
        return self.inner.create_module(spec)

    def exec_module(self, module):
        self.inner.exec_module(module)
        self.patch(module)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        patch = _PATCHES.get(name)
        if patch is None:
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is not None and spec.loader is not None:
            spec.loader = _Loader(spec.loader, patch)
        return spec


sys.meta_path.insert(0, _Finder())


def _chain_other_sitecustomize():
    """Run an image-provided sitecustomize that this file shadows, if any."""
    for entry in sys.path:
        candidate = os.path.join(entry or ".", "sitecustomize.py")
        if os.path.abspath(entry or ".") != _HERE and os.path.isfile(candidate):
            with open(candidate, encoding="utf-8") as handle:
                exec(compile(handle.read(), candidate, "exec"), {"__name__": "sitecustomize", "__file__": candidate})
            return


_chain_other_sitecustomize()
