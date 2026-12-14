"""CPU reference tests for Member 1's FP8 and MXFP4 codecs."""

import unittest

import numpy as np

from experiments.chonk_quantization.member_1_quantization.float_formats import (
    dequantize_fp8,
    dequantize_mxfp4,
    quantize_fp8,
    quantize_mxfp4,
)


class FP8CodecTest(unittest.TestCase):
    def test_e4m3fn_known_codes_and_scale(self):
        weight = np.array(
            [[0.0, -0.0, 1.0, -1.0, 448.0, -448.0, 0.015625, 0.001953125]],
            dtype=np.float32,
        )
        codes, scales = quantize_fp8(weight)
        np.testing.assert_array_equal(codes[0], [0x00, 0x80, 0x38, 0xB8, 0x7E, 0xFE, 0x08, 0x01])
        np.testing.assert_array_equal(scales, [[1.0]])
        decoded = dequantize_fp8(codes, scales)
        np.testing.assert_array_equal(decoded[0, [0, 2, 3, 4, 5, 6, 7]], weight[0, [0, 2, 3, 4, 5, 6, 7]])
        self.assertTrue(np.signbit(decoded[0, 1]))

    def test_block_scales_and_partial_edges(self):
        weight = np.zeros((129, 130), dtype=np.float32)
        weight[0, 0] = 448.0
        weight[128, 129] = 224.0
        codes, scales = quantize_fp8(weight)
        self.assertEqual(codes.dtype, np.uint8)
        self.assertEqual(codes.shape, weight.shape)
        self.assertEqual(scales.dtype, np.float32)
        self.assertEqual(scales.shape, (2, 2))
        np.testing.assert_array_equal(scales, [[1.0, 1.0], [1.0, 0.5]])
        np.testing.assert_allclose(dequantize_fp8(codes, scales), weight, atol=0.0)

    def test_fp8_midpoint_rounds_to_even(self):
        # With scale 1, 1.0625 is exactly halfway between FP8 1.0 (0x38)
        # and 1.125 (0x39); the even low bit selects 0x38.
        weight = np.array([[448.0, 1.0625]], dtype=np.float32)
        codes, scales = quantize_fp8(weight)
        self.assertEqual(int(codes[0, 1]), 0x38)
        self.assertEqual(float(scales[0, 0]), 1.0)

    def test_fp8_rejects_nonfinite_input(self):
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value), self.assertRaises(ValueError):
                quantize_fp8(np.array([[value]], dtype=np.float32))

    def test_normalization_matches_fp32_framework_midpoint(self):
        # With this BF16-representable maximum, FP32 normalization gives exactly
        # 21.0 (tie -> even code for 20.0). FP64 division gives 21.0000007 and
        # incorrectly picks the next FP8 code when matching Torch's FP32 path.
        weight = np.array([[0.162109375, 0.007598876953125]], dtype=np.float32)
        codes, _scales = quantize_fp8(weight)
        self.assertEqual(int(codes[0, 1]), 0x5A)

    def test_zero_matrix_uses_safe_scale(self):
        codes, scales = quantize_fp8(np.zeros((0, 0), dtype=np.float32))
        self.assertEqual(codes.shape, (0, 0))
        self.assertEqual(scales.shape, (0, 0))
        codes, scales = quantize_fp8(np.zeros((2, 3), dtype=np.float32))
        np.testing.assert_array_equal(codes, 0)
        np.testing.assert_array_equal(scales, 1.0)
        np.testing.assert_array_equal(dequantize_fp8(codes, scales), 0.0)


class MXFP4CodecTest(unittest.TestCase):
    def test_e2m1_known_codes_and_scale(self):
        weight = np.array(
            [[0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
              -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0, 0.0]],
            dtype=np.float32,
        )
        packed, scales = quantize_mxfp4(weight)
        self.assertEqual(packed.dtype, np.uint8)
        self.assertEqual(scales.dtype, np.uint8)
        np.testing.assert_array_equal(packed[0], [0x10, 0x32, 0x54, 0x76, 0xA9, 0xCB, 0xED, 0x0F])
        np.testing.assert_array_equal(scales, [[127]])
        np.testing.assert_array_equal(dequantize_mxfp4(packed, scales, weight.shape), weight)

    def test_mxfp4_midpoints_round_to_even(self):
        values = np.array([[0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0] + [6.0] * 25], dtype=np.float32)
        packed, scales = quantize_mxfp4(values)
        self.assertEqual(int(scales[0, 0]), 127)
        expected = np.array([0, 2, 2, 4, 4, 6, 6], dtype=np.uint8)
        unpacked_codes = np.empty(32, dtype=np.uint8)
        unpacked_codes[0::2] = packed[0] & 0x0F
        unpacked_codes[1::2] = packed[0] >> 4
        np.testing.assert_array_equal(unpacked_codes[:7], expected)

    def test_odd_input_width_is_padded_only_logically(self):
        weight = np.zeros((2, 33), dtype=np.float32)
        weight[0, :32] = np.linspace(-6.0, 6.0, 32, dtype=np.float32)
        weight[0, 32] = 1.5
        weight[1, 32] = -0.5
        packed, scales = quantize_mxfp4(weight)
        self.assertEqual(packed.shape, (2, 17))
        self.assertEqual(scales.shape, (2, 2))
        # The unused high nibble is the positive-zero code.
        self.assertEqual(int(packed[0, -1] >> 4), 0)
        self.assertEqual(int(packed[1, -1] >> 4), 0)
        decoded = dequantize_mxfp4(packed, scales, weight.shape)
        self.assertEqual(decoded.shape, weight.shape)
        np.testing.assert_allclose(decoded[:, 32], [1.5, -0.5], atol=0.0)

    def test_power_of_two_scale_and_zero_block(self):
        weight = np.zeros((1, 64), dtype=np.float32)
        weight[0, 0] = 7.0  # rounds max to 8, so dequantization scale is 2
        packed, scales = quantize_mxfp4(weight)
        np.testing.assert_array_equal(scales, [[128, 0]])
        self.assertEqual(float(dequantize_mxfp4(packed, scales, weight.shape)[0, 0]), 8.0)
        np.testing.assert_array_equal(dequantize_mxfp4(packed, scales, weight.shape)[0, 32:], 0.0)

    def test_mxfp4_rejects_nonfinite_input(self):
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value), self.assertRaises(ValueError):
                quantize_mxfp4(np.array([[value]], dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
