"""Nano's ROCm shared-expert startup guard; torch is a stub, so no GPU is needed."""

import sys
import unittest
from types import SimpleNamespace
from unittest import mock

from memt_sglang.validation import _validate_rocm_shared_experts, validate_server_args

ROCM = "7.2.0"
FLAG = "--disable-shared-experts-fusion"


def platform(hip):
    """Replace torch so that torch.version.hip reports the given platform."""
    torch = SimpleNamespace(version=SimpleNamespace(hip=hip))
    return mock.patch.dict(sys.modules, {"torch": torch})


class RocmSharedExpertTests(unittest.TestCase):
    def check(self, model, *, hip, disable_fusion):
        args = SimpleNamespace(disable_shared_experts_fusion=disable_fusion)
        with platform(hip):
            _validate_rocm_shared_experts(args, model)

    def test_nano_on_rocm_without_flag_is_refused(self):
        with self.assertRaisesRegex(ValueError, FLAG):
            self.check("memt-nano", hip=ROCM, disable_fusion=False)

    def test_nano_on_rocm_with_flag_is_accepted(self):
        self.check("memt-nano", hip=ROCM, disable_fusion=True)

    def test_nano_on_cuda_is_unaffected(self):
        self.check("memt-nano", hip=None, disable_fusion=False)

    def test_other_models_are_unaffected(self):
        for model in ("memt-flash", "memt-pro"):
            self.check(model, hip=ROCM, disable_fusion=False)

    def test_refused_before_other_server_checks(self):
        # args has only the fusion field, so any earlier check would fail first.
        args = SimpleNamespace(disable_shared_experts_fusion=False)
        with platform(ROCM), self.assertRaisesRegex(ValueError, FLAG):
            validate_server_args(
                args,
                "memt-nano",
                chunk_tokens=2048,
                model_path="/unused",
                runtime={},
            )


if __name__ == "__main__":
    unittest.main()
