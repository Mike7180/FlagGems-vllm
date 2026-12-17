# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Benchmark fused_save_compress_norm against the vendor-native baseline."""

import pytest
import torch

import flaggems_vllm
from baseline.fused_save_compress_norm import (
    ASCEND_STATE_BLOCK,
    DTYPES,
    IS_INPLACE,
    NATIVE_UNAVAILABLE_REASON,
    OP_NAME,
    build_inputs,
    native,
)

from . import base

pytestmark = [
    pytest.mark.fused_save_compress_norm,
    pytest.mark.skipif(
        not flaggems_vllm.runtime.torch_device_fn.is_available(),
        reason="accelerator device required",
    ),
]


class FusedSaveCompressNormBenchmark(base.Benchmark):
    DEFAULT_SHAPE_DESC = "num_tokens, num_reqs, block_nums, compress_ratio"

    def __init__(self, torch_op):
        super().__init__(OP_NAME, torch_op, DTYPES, is_inplace=IS_INPLACE)
        self.set_gems(flaggems_vllm.fused_save_compress_norm)

    def init_user_config(self):
        super().init_user_config()
        if self.torch_op is None:
            self.to_bench_metrics = [
                metric
                for metric in self.to_bench_metrics
                if metric not in ("latency_base", "speedup")
            ]

    def get_latency(self, op, *args, **kwargs):
        # The operator is in-place. Give each implementation an independent
        # copy so baseline state updates cannot affect the FlagGems timing.
        isolated_args = tuple(
            value.clone() if isinstance(value, torch.Tensor) else value
            for value in args
        )
        return super().get_latency(op, *isolated_args, **kwargs)

    def get_input_iter(self, dtype):
        for num_tokens, num_reqs, block_nums, compress_ratio in self.shapes:
            torch.manual_seed(42)
            binding = {
                "num_tokens": int(num_tokens),
                "num_reqs": int(num_reqs),
                "block_nums": int(block_nums),
                "compress_ratio": int(compress_ratio),
            }
            if flaggems_vllm.vendor_name == "ascend" and compress_ratio == 2:
                binding.update(
                    {
                        "capacity": ASCEND_STATE_BLOCK,
                        "reserve_block_zero": True,
                    }
                )
            args, _ = build_inputs(binding, dtype, self.device)
            yield args


@pytest.mark.fused_save_compress_norm
def test_fused_save_compress_norm():
    torch_op = native()
    if torch_op is None:
        print(
            "WARNING: vendor-native baseline unavailable for "
            f"{OP_NAME}: {NATIVE_UNAVAILABLE_REASON}; "
            "benchmarking FlagGems latency only"
        )
    FusedSaveCompressNormBenchmark(torch_op).run()
