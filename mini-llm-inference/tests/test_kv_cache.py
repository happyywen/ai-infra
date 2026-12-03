
import torch

from model.attention import CachedAttention


@torch.inference_mode()
def test_kv_cache() -> None:
    torch.manual_seed(42)

    device = "cuda"

    attention = CachedAttention(
        hidden_size=64
    ).to(device).eval()

    x = torch.randn(
        1, 8, 64, device=device
    )

    # 方式一：完整序列一次性计算
    full_output, _ = attention(x)

    # 方式二：先 Prefill，再逐步 Decode
    prompt_len = 4

    prefill_output, cache = attention(
        x[:, :prompt_len, :]
    )

    outputs = [prefill_output]

    for i in range(prompt_len, x.shape[1]):
        token = x[:, i:i + 1, :]

        output, cache = attention(
            token, past_kv=cache
        )

        outputs.append(output)

        print(
            f"Step {i}: "
            f"K={cache[0].shape}, "
            f"V={cache[1].shape}"
        )

    cached_output = torch.cat(
        outputs, dim=1
    )

    torch.testing.assert_close(
        cached_output,
        full_output,
        rtol=1e-4,
        atol=1e-5,
    )

    print("KV Cache correctness test passed!")


if __name__ == "__main__":
    test_kv_cache()
