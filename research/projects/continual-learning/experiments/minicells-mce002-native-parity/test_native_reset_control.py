"""CPU regression tests for the FLA cache reset boundary."""
import unittest

import torch

from native_reset_control import reset_cache, token_hash


class Cache:
    def __init__(self, layers, cursor):
        self.layers = layers
        self.cursor = cursor

    def to_legacy_cache(self):
        return tuple(self.layers)

    def get_seq_length(self):
        return self.cursor

    @classmethod
    def from_legacy_cache(cls, layers, seen_tokens):
        assert isinstance(layers, list)
        return cls(layers, seen_tokens)


def layer(i):
    tensor = torch.arange(i, i + 24, dtype=torch.float16).reshape(2, 3, 4).transpose(1, 2)
    return dict(recurrent_state=[tensor, None], conv_state=([torch.ones(3), torch.ones(3)],) * 3,
                attn_state=None, ffn_state=None)


class ResetTest(unittest.TestCase):
    def test_native_reset_preserves_exact_recurrence_and_native_empty_slots(self):
        original = Cache([layer(i) for i in range(24)], 558)
        reset, info = reset_cache(original, layers_expected=24)
        self.assertEqual(info["before"], dict(cursor=558, conv_layers=24, recurrent_layers=24))
        self.assertEqual(info["after"], dict(cursor=0, conv_layers=0, recurrent_layers=24))
        self.assertEqual(info["recurrent_before"], info["recurrent_after"])
        self.assertNotEqual(info["conv_before"]["sha256"], info["conv_after"]["sha256"])
        self.assertEqual(reset.get_seq_length(), 0)
        for old, new in zip(original.layers, reset.layers, strict=True):
            self.assertIs(old["recurrent_state"][0], new["recurrent_state"][0])
            self.assertEqual(new["conv_state"], ([None, None],) * 3)
            self.assertTrue(torch.is_tensor(old["conv_state"][0][0]))
        self.assertEqual(original.get_seq_length(), 558)

    def test_reset_rejects_an_unpopulated_or_wrong_size_cache(self):
        with self.assertRaises(RuntimeError):
            reset_cache(Cache([layer(0)], 0), layers_expected=1)
        with self.assertRaises(RuntimeError):
            reset_cache(Cache([layer(0)], 558), layers_expected=24)

    def test_reset_detects_recurrent_corruption_in_constructor(self):
        class Corrupt(Cache):
            @classmethod
            def from_legacy_cache(cls, layers, seen_tokens):
                item = layers[0]["recurrent_state"][0]
                layers[0]["recurrent_state"] = [item + 1, None]
                return cls(layers, seen_tokens)

        with self.assertRaises(RuntimeError):
            reset_cache(Corrupt([layer(0)], 558), layers_expected=1)

    def test_token_hash_binds_order(self):
        self.assertEqual(token_hash([1, 2]), token_hash([1, 2]))
        self.assertNotEqual(token_hash([1, 2]), token_hash([2, 1]))


if __name__ == "__main__":
    unittest.main()
