"""Regression tests for architecture-specific launch-command defaults.

Run with: python3 -m unittest scripts.test_llama_modchip_launch -v
"""

import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import llama_modchip as mc


def _hardware(ram_gib: float) -> mc.HardwareInfo:
    return mc.HardwareInfo(
        cpu_model="Test CPU",
        isa_flags=["AVX2"],
        has_avx512_vnni=False,
        has_avx2=True,
        num_ccds=1,
        l3_per_ccd_mb=32.0,
        total_l3_bytes=32 * 1024 * 1024,
        physical_core_cpus=list(range(8)),
        ram_total_gib=ram_gib,
        thp_mode="madvise",
    )


def _inkling(arch: str = "inkling2_loop") -> mc.GGUFModelInfo:
    return mc.GGUFModelInfo(
        path="/models/Inkling-2-Mini-Monza-RS-v3-Ultimate.gguf",
        filename="Inkling-2-Mini-Monza-RS-v3-Ultimate.gguf",
        file_size_gib=14.34,
        arch=arch,
        name="Inkling-2-Mini-V3-Certified",
        block_count=24,
        context_length=1048576,
        embedding_length=2304,
        head_count=24,
        attn_layers=24,
        ssm_layers=0,
        total_kv_heads=192,
        key_length=128,
        value_length=128,
        kv_bytes_per_tok_fp16=98304,
        kv_bytes_per_tok_q8q4=98304,
        expert_count=128,
        expert_used_count=8,
        expert_shared_count=0,
        expert_ffn_length=1152,
        expert_shared_ffn_length=0,
        expert_weights_norm=True,
        expert_weights_scale=8.0,
        effective_expert_units=8,
        has_mtp=False,
        ple_dim=0,
    )


class InklingLaunchProfileTest(unittest.TestCase):
    def _command(self, ram_gib: float, arch: str = "inkling2_loop") -> str:
        with mock.patch.dict(os.environ, {}, clear=True):
            profile = mc.compute_modchip_profile(_hardware(ram_gib), _inkling(arch))
            return mc.build_launch_command(
                profile, server_bin="/opt/llama-server", port=8789
            )

    def test_context_is_capped_like_the_installer_by_ram_tier(self):
        expected = {
            16.0: 16384,
            18.5: 16384,
            24.0: 32768,
            32.0: 32768,
            47.9: 32768,
            48.0: 65536,
            64.0: 65536,
        }
        for ram_gib, ctx in expected.items():
            with self.subTest(ram_gib=ram_gib):
                cmd = self._command(ram_gib)
                self.assertIn(f"-c {ctx} -np 1", cmd)
                self.assertIn("-ub 512", cmd)

    def test_inkling_uses_its_f16_fused_chat_profile(self):
        cmd = self._command(32.0)
        self.assertIn("--flash-attn on", cmd)
        self.assertIn("--cache-type-k f16 --cache-type-v f16", cmd)
        self.assertIn("--jinja", cmd)
        self.assertIn("--no-reasoning-preserve", cmd)
        self.assertIn("--ctx-checkpoints 64 --checkpoint-min-step 128", cmd)
        self.assertIn("--temp 0.6", cmd)
        self.assertIn("--reasoning-budget -1", cmd)
        self.assertNotIn("--reasoning-budget 0", cmd)

    def test_both_inkling_architecture_names_are_handled(self):
        for arch in ("inkling2", "inkling2_loop"):
            with self.subTest(arch=arch):
                self.assertIn("-c 32768 -np 1", self._command(24.0, arch))


if __name__ == "__main__":
    unittest.main()
