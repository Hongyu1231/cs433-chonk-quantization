"""Load optional Member 3 adapters before the pinned Apertus2 model is imported."""

import importlib.abc
import importlib.machinery
import linecache
import os
from pathlib import Path
import runpy
import sys

HERE = Path(__file__).resolve().parent
MEMBER1_SHIM = HERE.parents[1] / "member_1_quantization/vllm_shim/sitecustomize.py"
APERTUS2 = "vllm.model_executor.models.apertus2"
KDA_CONV_MODULE = "vllm.model_executor.layers.mamba.ops.causal_conv1d"
FUSED_MOE_MODULE = "vllm.model_executor.layers.fused_moe.fused_moe"
TRITON_EXPERTS_MODULE = "vllm.model_executor.layers.fused_moe.experts.triton_moe"
PROFILE = os.environ.get("CHONK_MEMBER3_NATIVE_PROFILE")


def source_transform(module_name):
    if PROFILE == "kda_convolution" and module_name == KDA_CONV_MODULE:
        from native_conv import extend_triton_source

        return extend_triton_source
    if PROFILE == "moe_experts":
        if module_name == FUSED_MOE_MODULE:
            from native_experts import extend_fused_moe_source

            return extend_fused_moe_source
        if module_name == TRITON_EXPERTS_MODULE:
            from native_experts import extend_triton_experts_source

            return extend_triton_experts_source
    return None


class ApertusLoader(importlib.abc.Loader):
    def __init__(self, original, transform):
        self.original = original
        self.transform = transform

    def create_module(self, spec):
        return self.original.create_module(spec)

    def exec_module(self, module):
        if self.transform:
            source = self.transform(self.original.get_source(module.__name__))
            filename = module.__file__
            linecache.cache[filename] = (
                len(source),
                None,
                source.splitlines(True),
                filename,
            )
            exec(compile(source, filename, "exec"), vars(module))
            return
        self.original.exec_module(module)
        from member3_native import patch_model

        patch_model(module, PROFILE)


class ApertusFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        transform = source_transform(fullname)
        if fullname != APERTUS2 and transform is None:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec and spec.loader:
            spec.loader = ApertusLoader(spec.loader, transform)
        return spec


# The Member 1 shim chains any image-provided sitecustomize from sys.path.
# Hide this directory during that call to avoid chaining back to ourselves.
original_path = sys.path[:]
try:
    sys.path[:] = [entry for entry in sys.path if Path(entry).resolve() != HERE]
    runpy.run_path(str(MEMBER1_SHIM))
finally:
    sys.path[:] = original_path

if PROFILE:
    sys.meta_path.insert(0, ApertusFinder())
