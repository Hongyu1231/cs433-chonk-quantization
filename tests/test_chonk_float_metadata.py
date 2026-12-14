"""Tests for Member 1's compressed-tensors FP8/MXFP4 metadata contract."""

import unittest

from experiments.chonk_quantization.member_1_quantization.float_metadata import (
    FLOAT8_DTYPE,
    quantization_config,
    tensor_layout,
)


class FloatMetadataTest(unittest.TestCase):
    def test_fp8_is_weight_only_block_128_and_uses_safetensors_tag(self):
        config = quantization_config("fp8", ["re:^model\\.layers\\.0\\.mlp\\.q_proj\\.weight$"])
        group = config["config_groups"]["group_0"]
        weights = group["weights"]

        self.assertEqual(FLOAT8_DTYPE, "F8_E4M3")
        self.assertEqual(config["format"], "float-quantized")
        self.assertEqual(group["format"], "float-quantized")
        self.assertEqual(weights["type"], "float")
        self.assertEqual(weights["strategy"], "block")
        self.assertEqual(weights["block_structure"], [128, 128])
        self.assertEqual(weights["scale_dtype"], "torch.float32")
        self.assertIsNone(group["input_activations"])
        self.assertIsNone(group["output_activations"])

    def test_fp4_alias_is_mxfp4_packed_group_32(self):
        config = quantization_config("fp4", ["model.layers.0.mlp.experts.0.down_proj"])
        group = config["config_groups"]["group_0"]
        weights = group["weights"]

        self.assertEqual(config["format"], "mxfp4-pack-quantized")
        self.assertEqual(weights["num_bits"], 4)
        self.assertEqual(weights["strategy"], "group")
        self.assertEqual(weights["group_size"], 32)
        self.assertEqual(weights["scale_dtype"], "torch.uint8")
        self.assertIsNone(weights["zp_dtype"])
        self.assertIsNone(group["input_activations"])

    def test_selectors_are_not_reinterpreted_and_result_is_fresh(self):
        targets = ["re:^model\\.layers\\.0\\.a$", "Linear"]
        ignored = ["re:^lm_head$"]
        first = quantization_config("mxfp4", targets, ignored)
        second = quantization_config("mxfp4", targets, ignored)
        self.assertEqual(first["config_groups"]["group_0"]["targets"], targets)
        self.assertEqual(first["ignore"], ignored)
        first["config_groups"]["group_0"]["targets"].append("changed")
        self.assertEqual(second["config_groups"]["group_0"]["targets"], targets)

    def test_invalid_precision_and_empty_targets_fail(self):
        with self.assertRaisesRegex(ValueError, "NVFP4"):
            quantization_config("nvfp4", ["Linear"])
        with self.assertRaisesRegex(ValueError, "at least one"):
            quantization_config("fp8", [])

    def test_tensor_layout_uses_fp8_blocks_and_mxfp4_packing(self):
        self.assertEqual(
            tensor_layout("fp8", "model.layers.0.mlp.q_proj", (257, 65)),
            [
                ("model.layers.0.mlp.q_proj.weight", "F8_E4M3", (257, 65)),
                ("model.layers.0.mlp.q_proj.weight_scale", "F32", (3, 1)),
            ],
        )
        self.assertEqual(
            tensor_layout("fp4", "model.layers.0.mlp.experts.0.down_proj.weight", (3, 65)),
            [
                ("model.layers.0.mlp.experts.0.down_proj.weight_packed", "U8", (3, 33)),
                ("model.layers.0.mlp.experts.0.down_proj.weight_scale", "U8", (3, 3)),
            ],
        )


if __name__ == "__main__":
    unittest.main()
