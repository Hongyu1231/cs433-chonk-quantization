"""Align the input to the pinned Apertus2 KDA decay-output linear."""

import importlib.abc
import importlib.machinery
from pathlib import Path
import runpy
import sys

HERE = Path(__file__).resolve().parent
APERTUS2 = "vllm.model_executor.models.apertus2"
MEMBER1_SHIM = HERE.parents[1] / "member_1_quantization/vllm_shim/sitecustomize.py"


class DecayLoader(importlib.abc.Loader):
    def __init__(self, original):
        self.original = original

    def create_module(self, spec):
        return self.original.create_module(spec)

    def exec_module(self, module):
        source = self.original.get_source(APERTUS2)
        call = "self.f_b_proj(f_a)[0]"
        if source.count(call) != 1:
            raise ValueError("unexpected pinned KDA decay-output call")
        # Hide the copy from Inductor's layout optimizer. Both the row stride
        # and the base pointer must be aligned when the GEMM reads the result.
        source = source.replace(call, "self.f_b_proj(_member3_dense_decay(f_a))[0]")
        exec(compile(source, module.__file__, "exec"), vars(module))
        torch = module.torch

        @torch.library.custom_op("member3::dense_decay_input", mutates_args=())
        def dense_decay_input(value: torch.Tensor) -> torch.Tensor:
            return value.clone(memory_format=torch.contiguous_format)

        @dense_decay_input.register_fake
        def fake_dense_decay_input(value):
            return value.new_empty(value.shape)

        module._member3_dense_decay = dense_decay_input
        layer = module.Apertus2KDAAttention
        init = layer.__init__

        def initialize(self, *args, **kwargs):
            init(self, *args, **kwargs)
            if scheme := getattr(self.f_b_proj, "scheme", None):
                print(
                    f"[member3-native] kda_decay_output dense decay input: {type(scheme).__name__}",
                    file=sys.stderr,
                    flush=True,
                )

        layer.__init__ = initialize
        print(
            "[member3-native] profile active: kda_decay_output",
            file=sys.stderr,
            flush=True,
        )


class DecayFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != APERTUS2:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec and spec.loader:
            spec.loader = DecayLoader(spec.loader)
        return spec


original_path = sys.path[:]
try:
    sys.path[:] = [entry for entry in sys.path if Path(entry).resolve() != HERE]
    runpy.run_path(str(MEMBER1_SHIM))
finally:
    sys.path[:] = original_path
sys.meta_path.insert(0, DecayFinder())
