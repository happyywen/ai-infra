
import math

import torch
from torch import nn

from memory.paged_kv_cache import PagedKVCache


class PagedCachedAttention(nn.Module):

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

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        cache: PagedKVCache,
        block_table: list[int],
        past_len: int,
    ) -> torch.Tensor:
        """
        x: [T_new, D]

        past_len:
            当前请求已经缓存的 Token 数量。

        block_table:
            已经分配好的物理 Block ID 列表。

        返回:
            output: [T_new, D]

        假设输入非空，且 Block Table 容量足够。
        """

        T_new, D = x.shape
        # TODO 1:
        # 计算新增 Token 的 Q、K、V
        q = self.q_proj(x)
        k_new = self.k_proj(x)
        v_new = self.v_proj(x)
        # TODO 2:
        # 将新增 K、V 写入 PagedKVCache
        # 注意 token_pos 不是从 0 开始
        for i in range(T_new):
            cache.write(block_table=block_table, token_pos=past_len + i, k=k_new[i], v = v_new[i])
        # TODO 3:
        # 计算更新后的序列长度
        # 读取完整的历史及新增 K、V
        new_len = past_len + T_new
        k_all, v_all = cache.read(block_table=block_table, seq_len=new_len)
        # TODO 4:
        # 计算 Attention Scores
        scores = q @ k_all.transpose(-2, -1) / math.sqrt(self.hidden_size)
        # TODO 5:
        # 根据 Query 的绝对位置构造 causal mask
        q_pos = torch.arange(past_len, past_len + T_new, device=x.device)
        kv_pos = torch.arange(new_len, device=x.device)
        masks = q_pos[ :, None] < kv_pos[None, :]
        # TODO 6:
        # masked_fill、softmax、与 V 相乘
        scores = scores.masked_fill(masks, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        return attn @ v_all
