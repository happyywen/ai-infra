import torch

from memory.paged_kv_cache import PagedKVCache


def test_non_contiguous_blocks() -> None:

    cache = PagedKVCache(
        num_blocks=8,
        block_size=4,
        hidden_size=16,
    )

    block_table = [3, 1, 6]
    seq_len = 10

    k_ref = torch.randn(seq_len, 16)
    v_ref = torch.randn(seq_len, 16)

    for pos in range(seq_len):
        cache.write(
            block_table,
            pos,
            k_ref[pos],
            v_ref[pos],
        )

    k, v = cache.read(
        block_table, seq_len
    )

    torch.testing.assert_close(k, k_ref)
    torch.testing.assert_close(v, v_ref)