# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

import unittest
from unittest.mock import patch

import torch

from megatron.core.dist_checkpointing import exchange_utils


class TestBroadcastE8M0(unittest.TestCase):
    @unittest.skipUnless(hasattr(torch, "float8_e8m0fnu"), "Requires the E8M0 dtype")
    def test_broadcast_preserves_checkpoint_dtype_and_bytes(self):
        bits = torch.arange(256, dtype=torch.uint8).reshape(32, 8)
        e8m0 = bits.view(torch.float8_e8m0fnu)
        shard = ("weight_scale_inv", (0, 0), None)
        distribution = exchange_utils.ShardDistribution(
            {shard: 0}, {shard}, {}, {shard: [0, 1]}
        )

        for rank in (0, 1):
            with self.subTest(rank=rank):
                local = e8m0 if rank == 0 else torch.empty_like(e8m0)

                def broadcast(tensor, *, src, group, async_op):
                    # Model the runtime's NCCL dtype restriction at the actual
                    # collective call site while running the test on CPU.
                    self.assertEqual(tensor.dtype, torch.uint8)
                    self.assertEqual(tensor.data_ptr(), local.data_ptr())
                    self.assertEqual(src, 0)
                    self.assertFalse(async_op)
                    tensor.copy_(bits)

                def allocate(shard_id, needed, metadata, tensors):
                    tensors[shard_id] = local
                    return local, local.device

                with (
                    patch.object(torch.Tensor, "cuda", lambda tensor: tensor),
                    patch.object(torch.distributed, "get_rank", return_value=rank),
                    patch.object(torch.distributed, "broadcast", side_effect=broadcast),
                    patch.object(exchange_utils, "_get_empty_tensor_for_exchange", allocate),
                ):
                    loaded = exchange_utils.exchange_loaded_tensors_broadcast(
                        {shard: local} if rank == 0 else {}, {}, distribution
                    )[shard]

                self.assertEqual(loaded.dtype, e8m0.dtype)
                self.assertTrue(torch.equal(loaded.view(torch.uint8), bits))


if __name__ == "__main__":
    unittest.main()
