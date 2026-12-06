import torch

from memory.paged_kv_cache import PagedKVCache
from model.paged_attention import PagedCachedAttention


def reference_attention(model, x, past_len=0, past_k=None, past_v=None):
    """普通 attention 参考实现（含正确 causal mask）。"""
    q = model.q_proj(x)
    k_new = model.k_proj(x)
    v_new = model.v_proj(x)

    if past_k is not None:
        k = torch.cat([past_k, k_new], dim=0)
        v = torch.cat([past_v, v_new], dim=0)
    else:
        k, v = k_new, v_new

    T_new = x.shape[0]
    total_len = k.shape[0]
    D = q.shape[-1]

    scores = q @ k.T / (D ** 0.5)

    q_pos = torch.arange(past_len, past_len + T_new)
    k_pos = torch.arange(total_len)
    mask = k_pos.unsqueeze(0) > q_pos.unsqueeze(1)
    scores = scores.masked_fill(mask, float("-inf"))

    return torch.softmax(scores, dim=-1) @ v


# ----------------------------------------------------------------------
# [1] 完整 Prefill 与普通 Attention 一致
# ----------------------------------------------------------------------
@torch.no_grad()
def test_full_prefill_matches_attention():
    torch.manual_seed(0)
    D = 16
    model = PagedCachedAttention(D).eval()
    x = torch.randn(10, D)

    expected = reference_attention(model, x)

    cache = PagedKVCache(num_blocks=8, block_size=4, hidden_size=D)
    block_table = [3, 1, 6]
    actual = model(x, cache, block_table, 0)

    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)


# ----------------------------------------------------------------------
# [2] Prefill + 单 Token Decode 结果一致
# ----------------------------------------------------------------------
@torch.no_grad()
def test_prefill_plus_decode_matches_attention():
    torch.manual_seed(42)
    D = 16
    model = PagedCachedAttention(D).eval()
    x = torch.randn(10, D)

    expected = reference_attention(model, x)

    cache = PagedKVCache(num_blocks=8, block_size=4, hidden_size=D)
    block_table = [3, 1, 6]

    outputs = [model(x[:7], cache, block_table, 0)]
    for pos in range(7, 10):
        outputs.append(model(x[pos:pos + 1], cache, block_table, past_len=pos))

    actual = torch.cat(outputs, dim=0)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)


# ----------------------------------------------------------------------
# [3] 跨越 Block 边界时结果正确
# ----------------------------------------------------------------------
@torch.no_grad()
def test_cross_block_boundary():
    torch.manual_seed(1)
    D = 16
    model = PagedCachedAttention(D).eval()
    x = torch.randn(10, D)
    expected = reference_attention(model, x)

    # (a) 一次性 prefill，跨 3 个物理 block（非连续）
    cache = PagedKVCache(num_blocks=8, block_size=4, hidden_size=D)
    block_table = [5, 2, 7]
    torch.testing.assert_close(
        model(x, cache, block_table, 0), expected, atol=1e-5, rtol=1e-4
    )

    # (b) 逐 token 写入，每次都可能跨 boundary
    cache2 = PagedKVCache(num_blocks=8, block_size=4, hidden_size=D)
    block_table2 = [1, 3, 6]
    outs = [
        model(x[pos:pos + 1], cache2, block_table2, past_len=pos)
        for pos in range(10)
    ]
    torch.testing.assert_close(
        torch.cat(outs, dim=0), expected, atol=1e-5, rtol=1e-4
    )


# ----------------------------------------------------------------------
# [4] 一次追加多个 Token 时 causal mask 正确
# ----------------------------------------------------------------------
@torch.no_grad()
def test_multi_token_append_causal_mask():
    torch.manual_seed(2)
    D = 16
    model = PagedCachedAttention(D).eval()
    x = torch.randn(12, D)

    expected = reference_attention(model, x)

    # 分三段追加：5 + 4 + 3，每段内部都含 causal mask
    cache = PagedKVCache(num_blocks=8, block_size=4, hidden_size=D)
    block_table = [3, 1, 6, 0]
    outs = [
        model(x[:5], cache, block_table, 0),
        model(x[5:9], cache, block_table, 5),
        model(x[9:12], cache, block_table, 9),
    ]
    actual = torch.cat(outs, dim=0)

    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)

    # 直接断言 mask 语义：新段里第 i 个 token 不能看到同段后续 token
    # （用一次纯 forward 无法单独断言，所以这里通过差异比较来间接验证：
    #  第 6 个 token 只能看到 0..6，如果 mask 错误，结果必偏离）
    q6 = model(x[6:7], cache, block_table, past_len=6)
    torch.testing.assert_close(
        q6, expected[6:7], atol=1e-5, rtol=1e-4
    )


# ----------------------------------------------------------------------
# [5] 不同请求使用独立 Block 时互不干扰
# ----------------------------------------------------------------------
@torch.no_grad()
def test_independent_requests_share_cache():
    torch.manual_seed(3)
    D = 16
    model = PagedCachedAttention(D).eval()

    x1 = torch.randn(6, D)
    x2 = torch.randn(6, D)

    expected1 = reference_attention(model, x1)
    expected2 = reference_attention(model, x2)

    # 同一个 cache 实例，两个请求用不相交的 block_table
    cache = PagedKVCache(num_blocks=16, block_size=4, hidden_size=D)
    block_table1 = [0, 1]     # 请求 1 → physical block 0, 1
    block_table2 = [2, 3]     # 请求 2 → physical block 2, 3

    # 交错执行，验证不会串
    out1a = model(x1[:3], cache, block_table1, 0)
    out2a = model(x2[:3], cache, block_table2, 0)
    out1b = model(x1[3:], cache, block_table1, 3)
    out2b = model(x2[3:], cache, block_table2, 3)

    actual1 = torch.cat([out1a, out1b], dim=0)
    actual2 = torch.cat([out2a, out2b], dim=0)

    torch.testing.assert_close(actual1, expected1, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(actual2, expected2, atol=1e-5, rtol=1e-4)


# ----------------------------------------------------------------------
# 附带：seq_len == 0 与 read 空序列
# ----------------------------------------------------------------------
def test_empty_read():
    cache = PagedKVCache(num_blocks=4, block_size=4, hidden_size=16)
    k, v = cache.read(block_table=[0], seq_len=0)
    assert k.shape == (0, 16) and v.shape == (0, 16)