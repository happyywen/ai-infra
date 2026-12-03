import math

import pytest
import torch

from model.kv_cache import StaticKVCache


# ---------------------------------------------------------------------------
# 辅助：一个最小可用的 attention 函数，同时支持 dynamic 与 static cache，
# 用来做“Dynamic 与 Static 输出比较”的场景。
# ---------------------------------------------------------------------------

def _project(x, w):
    return x @ w.t()


@torch.inference_mode()
def _attention_forward(
    x: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    cache: StaticKVCache | None = None,
):
    """一次性实现 dynamic past_kv 与 static cache 两条路径。

    两者语义完全一致：
      - dynamic 路径：past_kv=None 表示从头算，否则 torch.cat 拼历史。
      - static 路径：cache.update() 原地写入并返回有效 K/V。

    返回 (output, new_past_kv, cache)。
    """
    B, T, D = x.shape
    q = _project(x, wq)
    k = _project(x, wk)
    v = _project(x, wv)

    if cache is not None:
        past_len = cache.length
        k_all, v_all = cache.update(k, v)
    elif past_kv is not None:
        past_k, past_v = past_kv
        past_len = past_k.shape[1]
        k_all = torch.cat([past_k, k], dim=1)
        v_all = torch.cat([past_v, v], dim=1)
    else:
        past_len = 0
        k_all, v_all = k, v

    scores = (q @ k_all.transpose(-2, -1)) / math.sqrt(D)

    q_pos = torch.arange(past_len, past_len + T, device=x.device)
    k_pos = torch.arange(k_all.shape[1], device=x.device)
    mask = q_pos[:, None] < k_pos[None, :]
    scores = scores.masked_fill(mask, float("-inf"))
    attn = torch.softmax(scores, dim=-1)
    output = attn @ v_all

    return output, (k_all, v_all), cache


@torch.inference_mode()
def _decode_with_static(x, prompt_len, wq, wk, wv, cache):
    B, S, D = x.shape
    cache.reset()
    _attention_forward(x[:, :prompt_len], wq, wk, wv, cache=cache)
    outputs = []
    for i in range(prompt_len, S):
        out, _, _ = _attention_forward(
            x[:, i : i + 1], wq, wk, wv, cache=cache
        )
        outputs.append(out)
    if not outputs:
        return x.new_empty(B, 0, D)          # ← 空列表保护
    return torch.cat(outputs, dim=1)


@torch.inference_mode()
def _decode_with_dynamic(x, prompt_len, wq, wk, wv):
    B, S, D = x.shape
    _, past_kv, _ = _attention_forward(x[:, :prompt_len], wq, wk, wv)
    outputs = []
    for i in range(prompt_len, S):
        out, past_kv, _ = _attention_forward(
            x[:, i : i + 1], wq, wk, wv, past_kv=past_kv
        )
        outputs.append(out)
    if not outputs:
        return x.new_empty(B, 0, D)          # ← 空列表保护
    return torch.cat(outputs, dim=1)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

D = 16
B = 2


@pytest.fixture
def cache():
    return StaticKVCache(
        batch_size=B,
        max_seq_len=8,
        hidden_size=D,
        device="cpu",
        dtype=torch.float32,
    )


@pytest.fixture
def weights():
    g = torch.Generator().manual_seed(0)
    wq = torch.randn(D, D, generator=g)
    wk = torch.randn(D, D, generator=g)
    wv = torch.randn(D, D, generator=g)
    return wq, wk, wv


def _mk_kv(T: int):
    g = torch.Generator().manual_seed(T * 100 + 1)
    k = torch.randn(B, T, D, generator=g)
    v = torch.randn(B, T, D, generator=g)
    return k, v


# ---------------------------------------------------------------------------
# 基本长度 / 内容一致性
# ---------------------------------------------------------------------------

@torch.inference_mode()
def test_prefill_4_tokens(cache):
    k, v = _mk_kv(4)
    k_all, v_all = cache.update(k, v)

    assert cache.length == 4
    assert k_all.shape == (B, 4, D)
    assert v_all.shape == (B, 4, D)
    torch.testing.assert_close(k_all, k)
    torch.testing.assert_close(v_all, v)


@torch.inference_mode()
def test_decode_1_token(cache):
    k0, v0 = _mk_kv(4)
    cache.update(k0, v0)

    k1, v1 = _mk_kv(1)
    k_all, v_all = cache.update(k1, v1)

    assert cache.length == 5
    assert k_all.shape == (B, 5, D)
    # 前 4 个还是老的，第 5 个是新的
    torch.testing.assert_close(k_all[:, :4], k0)
    torch.testing.assert_close(k_all[:, 4:], k1)
    torch.testing.assert_close(v_all[:, :4], v0)
    torch.testing.assert_close(v_all[:, 4:], v1)


@torch.inference_mode()
def test_append_2_tokens(cache):
    k0, v0 = _mk_kv(4)
    cache.update(k0, v0)

    k1, v1 = _mk_kv(1)
    cache.update(k1, v1)

    k2, v2 = _mk_kv(2)
    k_all, v_all = cache.update(k2, v2)

    assert cache.length == 7
    assert k_all.shape == (B, 7, D)
    torch.testing.assert_close(k_all[:, 5:], k2)
    torch.testing.assert_close(v_all[:, 5:], v2)


# ---------------------------------------------------------------------------
# 容量溢出
# ---------------------------------------------------------------------------

@torch.inference_mode()
def test_exceed_capacity_raises(cache):
    k0, v0 = _mk_kv(8)
    cache.update(k0, v0)
    assert cache.length == 8

    k1, v1 = _mk_kv(1)
    with pytest.raises(RuntimeError, match="KV Cache capacity exceeded"):
        cache.update(k1, v1)

    # 失败后状态不变
    assert cache.length == 8

    # 一次追加超过剩余容量也要报错
    cache.reset()
    k_big, v_big = _mk_kv(9)
    with pytest.raises(RuntimeError, match="KV Cache capacity exceeded"):
        cache.update(k_big, v_big)
    assert cache.length == 0


# ---------------------------------------------------------------------------
# reset
# ---------------------------------------------------------------------------

@torch.inference_mode()
def test_reset(cache):
    k, v = _mk_kv(4)
    cache.update(k, v)
    assert cache.length == 4

    cache.reset()
    assert cache.length == 0

    k_all, v_all = cache.get()
    assert k_all.shape == (B, 0, D)
    assert v_all.shape == (B, 0, D)

    # reset 后可以继续写入
    k2, v2 = _mk_kv(3)
    k_all, v_all = cache.update(k2, v2)
    assert cache.length == 3
    torch.testing.assert_close(k_all, k2)


# ---------------------------------------------------------------------------
# get() 返回视图（零拷贝）且随 update 变化
# ---------------------------------------------------------------------------

@torch.inference_mode()
def test_get_returns_view(cache):
    k, v = _mk_kv(4)
    cache.update(k, v)

    k_view, v_view = cache.get()
    assert k_view.shape == (B, 4, D)
    assert k_view.data_ptr() == cache.k_cache.data_ptr()

    # get() 拿到的视图在后续 update 后能看到新数据
    k2, v2 = _mk_kv(2)
    cache.update(k2, v2)

    k_view2, _ = cache.get()
    torch.testing.assert_close(k_view2[:, 4:], k2)


# ---------------------------------------------------------------------------
# 底层缓存地址不变（证明是原地写入而非重新分配）
# ---------------------------------------------------------------------------

@torch.inference_mode()
def test_cache_ptr_stable(cache):
    old_k_ptr = cache.k_cache.data_ptr()
    old_v_ptr = cache.v_cache.data_ptr()

    k, v = _mk_kv(4)
    cache.update(k, v)
    assert cache.k_cache.data_ptr() == old_k_ptr
    assert cache.v_cache.data_ptr() == old_v_ptr

    k2, v2 = _mk_kv(1)
    cache.update(k2, v2)
    assert cache.k_cache.data_ptr() == old_k_ptr
    assert cache.v_cache.data_ptr() == old_v_ptr

    cache.reset()
    assert cache.k_cache.data_ptr() == old_k_ptr
    assert cache.v_cache.data_ptr() == old_v_ptr


# ---------------------------------------------------------------------------
# Dynamic 与 Static 端到端输出一致
# ---------------------------------------------------------------------------

@torch.inference_mode()
@pytest.mark.parametrize("prompt_len,decode_steps", [
    (4, 4),
    (1, 7),
    (8, 0),
    (5, 3),
])
def test_static_matches_dynamic(weights, prompt_len, decode_steps):
    wq, wk, wv = weights
    seq_len = prompt_len + decode_steps

    g = torch.Generator().manual_seed(prompt_len * 10 + decode_steps)
    x = torch.randn(B, seq_len, D, generator=g)

    cache = StaticKVCache(
        batch_size=B,
        max_seq_len=seq_len,   # 刚好够
        hidden_size=D,
        device="cpu",
        dtype=torch.float32,
    )

    out_static = _decode_with_static(
        x, prompt_len, wq, wk, wv, cache
    )
    out_dynamic = _decode_with_dynamic(
        x, prompt_len, wq, wk, wv
    )

    assert out_static.shape == (B, decode_steps, D)
    assert out_dynamic.shape == (B, decode_steps, D)
    torch.testing.assert_close(
        out_static, out_dynamic, rtol=1e-4, atol=1e-5
    )


@torch.inference_mode()
def test_static_capacity_exactly_fits(weights):
    """capacity 恰好等于 prompt + decode 步数，不应报错。"""
    wq, wk, wv = weights
    prompt_len, decode_steps = 3, 5
    seq_len = prompt_len + decode_steps

    g = torch.Generator().manual_seed(7)
    x = torch.randn(B, seq_len, D, generator=g)

    cache = StaticKVCache(
        batch_size=B,
        max_seq_len=seq_len,
        hidden_size=D,
        device="cpu",
    )

    out = _decode_with_static(x, prompt_len, wq, wk, wv, cache)
    assert cache.length == seq_len
    assert out.shape == (B, decode_steps, D)


# ---------------------------------------------------------------------------
# 与纯 PyTorch 参考实现对比（不依赖任何 cache，全量重算）
# ---------------------------------------------------------------------------

@torch.inference_mode()
def test_static_matches_full_recompute(weights):
    """每一步都把完整序列重新算一遍，作为最强参考。"""
    wq, wk, wv = weights
    prompt_len, decode_steps = 4, 3
    seq_len = prompt_len + decode_steps

    g = torch.Generator().manual_seed(123)
    x = torch.randn(B, seq_len, D, generator=g)

    cache = StaticKVCache(
        batch_size=B,
        max_seq_len=seq_len,
        hidden_size=D,
        device="cpu",
    )
    out_cached = _decode_with_static(x, prompt_len, wq, wk, wv, cache)

    # 全量重算：每步把 [0..t] 整体送进去
    refs = []
    for t in range(prompt_len, seq_len):
        out, _, _ = _attention_forward(
            x[:, : t + 1], wq, wk, wv
        )
        refs.append(out[:, -1:, :])
    ref = torch.cat(refs, dim=1)

    torch.testing.assert_close(out_cached, ref, rtol=1e-4, atol=1e-5)