
import statistics
import time
from collections.abc import Callable

import torch

from model.attention import CachedAttention


@torch.inference_mode()
def decode_without_cache(
    attention: CachedAttention,
    x: torch.Tensor,
    prompt_len: int,
) -> torch.Tensor:

    # Prefill
    attention(x[:, :prompt_len, :])

    outputs: list[torch.Tensor] = []

    for i in range(prompt_len, x.shape[1]):

        # TODO 1:
        # 将截至当前位置的完整序列输入 attention
        # 取最后一个位置的输出
        # 将输出加入 outputs

        out, _ = attention(x[:, : i + 1, :])
        outputs.append(out[:, -1 : , :])

    return torch.cat(outputs, dim=1)


@torch.inference_mode()
def decode_with_cache(
    attention: CachedAttention,
    x: torch.Tensor,
    prompt_len: int,
) -> torch.Tensor:

    # TODO 2:
    # 执行 Prefill，获取初始 KV Cache
    _, past_kv = attention(x[:, :prompt_len, :])

    outputs: list[torch.Tensor] = []

    for i in range(prompt_len, x.shape[1]):

        # TODO 3:
        # 只输入当前位置的 Token
        # 使用并更新历史 KV Cache
        # 将输出加入 outputs
        out, past_kv = attention(x[:, i : i + 1, :], past_kv)
        outputs.append(out)
        

    return torch.cat(outputs, dim=1)



def benchmark(
    fn: Callable[[], torch.Tensor],
    warmup: int = 3,
    repeat: int = 10,
) -> float:

    for _ in range(warmup):
        fn()

    torch.cuda.synchronize()

    times: list[float] = []

    for _ in range(repeat):

        torch.cuda.synchronize()
        start = time.perf_counter()

        fn()

        torch.cuda.synchronize()
        end = time.perf_counter()

        times.append((end - start) * 1000)

    return statistics.median(times)


def main() -> None:
    torch.manual_seed(42)

    device = "cuda"
    hidden_size = 128
    decode_steps = 32

    attention = CachedAttention(
        hidden_size
    ).to(device).eval()

    for prompt_len in [128, 512, 1024, 2048]:

        x = torch.randn(
            1,
            prompt_len + decode_steps,
            hidden_size,
            device=device,
        )

        # 先验证正确性，再测试性能
        out1 = decode_without_cache(
            attention, x, prompt_len
        )

        out2 = decode_with_cache(
            attention, x, prompt_len
        )

        torch.testing.assert_close(
            out1,
            out2,
            rtol=1e-4,
            atol=1e-5,
        )

        t1 = benchmark(
            lambda: decode_without_cache(
                attention, x, prompt_len
            )
        )

        t2 = benchmark(
            lambda: decode_with_cache(
                attention, x, prompt_len
            )
        )

        print(
            f"Prompt={prompt_len:4d} | "
            f"No Cache={t1:8.3f} ms | "
            f"KV Cache={t2:8.3f} ms | "
            f"Speedup={t1 / t2:.2f}x"
        )


if __name__ == "__main__":
    main()
