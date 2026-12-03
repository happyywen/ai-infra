
import math

import torch
from torch import nn
from kv_cache import StaticKVCache


KVCache = tuple[torch.Tensor, torch.Tensor]


class CachedAttention(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()

        self.hidden_size = hidden_size

        self.q_proj = nn.Linear(
            hidden_size, hidden_size, bias=False
        )
        self.k_proj = nn.Linear(
            hidden_size, hidden_size, bias=False
        )
        self.v_proj = nn.Linear(
            hidden_size, hidden_size, bias=False
        )

    def forward(
        self,
        x: torch.Tensor,
        past_kv: KVCache | None = None,
    ) -> tuple[torch.Tensor, KVCache]:

        # x: [B, T, D]
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        past_len = 0

        if past_kv is not None:
            past_k, past_v = past_kv

            past_len = past_k.shape[1]

            # TODO 1:
            # 将历史 K、V 与新 K、V
            # 沿序列长度维度拼接
            k = torch.cat([past_k, k], dim=1)
            v = torch.cat([past_v, v], dim=1)

        scores = (
            q @ k.transpose(-2, -1)
        ) / math.sqrt(self.hidden_size)

        q_len = q.shape[1]
        kv_len = k.shape[1]

        # Query 在完整序列中的绝对位置
        q_pos = torch.arange(
            past_len,
            past_len + q_len,
            device=x.device,
        )

        k_pos = torch.arange(
            kv_len, device=x.device
        )

        # TODO 2:
        # 构造 causal mask
        # 每个 Query 只能看到当前位置及之前的 Key
        # mask 的形状应为 [q_len, kv_len]
        mask = q_pos[:, None] < k_pos[None, :]


        # TODO 3:
        # 使用 masked_fill 屏蔽未来位置
        # 对 scores 的最后一个维度执行 softmax
        # 再与 v 相乘，得到 output
        scores = scores.masked_fill(mask, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        output = attn @ v

        
        # TODO 4:
        # 返回 output 和更新后的 KV Cache
        return output, (k, v)
        

    def forward_static(
        self,
        x: torch.Tensor,
        cache: StaticKVCache,
    ) -> torch.Tensor:
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        past_len = cache.length

        k, v = cache.update(k, v)

        scores = (q @ k.transpose(-2, -1))/ math.sqrt(self.hidden_size)

        q_len = q.shape[1]
        kv_len = k.shape[1]

        q_pos = torch.arange(past_len, past_len + q_len, device=x.device)
        kv_pos = torch.arange(kv_len, device=x.device)

        masks = q_pos[:, None] < kv_pos[None, :]
        scores = scores.masked_fill(masks, float("-inf"))

        attn = torch.softmax(scores, dim=-1)
        return attn @ v



