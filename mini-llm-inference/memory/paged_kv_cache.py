
import torch

KVCache = tuple[torch.Tensor, torch.Tensor]


class PagedKVCache:

    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        hidden_size: int,
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:

        self.num_blocks = num_blocks
        self.block_size = block_size
        self.hidden_size = hidden_size

        shape = (
            num_blocks,
            block_size,
            hidden_size,
        )

        self.k_cache = torch.zeros(
            shape, device=device, dtype=dtype
        )

        self.v_cache = torch.zeros(
            shape, device=device, dtype=dtype
        )

    def get_slot(
        self,
        block_table: list[int],
        token_pos: int,
    ) -> tuple[int, int]:
        """
        返回：
            physical_block_id
            offset

        假设 block_table 已由分配器正确建立，
        token_pos 非负且处于映射范围内。
        """

        # TODO 1: 完成逻辑地址到物理地址的转换

        logical_pos = token_pos // self.block_size
        offset = token_pos % self.block_size
        return block_table[logical_pos], offset

    @torch.no_grad()
    def write(
        self,
        block_table: list[int],
        token_pos: int,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> None:
        """
        将一个 Token 的 K、V 写入缓存。

        k.shape = [hidden_size]
        v.shape = [hidden_size]
        """

        # TODO 2: 找到物理位置
        physical_block_id, offset = self.get_slot(block_table, token_pos)

        # TODO 3: 写入对应的 K 和 V
        self.k_cache[physical_block_id, offset, :] = k
        self.v_cache[physical_block_id, offset, :] = v
        

    def read(
        self,
        block_table: list[int],
        seq_len: int,
    ) -> KVCache:
        """
        按照逻辑 Token 顺序读取历史 KV。

        返回：
            k: [seq_len, hidden_size]
            v: [seq_len, hidden_size]

        seq_len 可以为 0。
        """

        # TODO 4: 按照逻辑顺序读取 KV
        if seq_len == 0:
            empty_k = self.k_cache.new_empty((0, self.hidden_size))
            empty_v = self.v_cache.new_empty((0, self.hidden_size))
            return empty_k, empty_v

        num_logical_blocks = (seq_len + self.block_size - 1) // self.block_size

        k_blocks = []
        v_blocks = []

        for logical_block_id in range(num_logical_blocks):
            start = logical_block_id * self.block_size
            end = min(seq_len, start + self.block_size)
            count = end - start
            k_blocks.append(self.k_cache[block_table[logical_block_id], :count, :])
            v_blocks.append(self.v_cache[block_table[logical_block_id], :count, :])
        # TODO 5: 返回拼接后的 Tensor
        k = torch.cat(k_blocks, dim=0)
        v = torch.cat(v_blocks, dim=0)
        return k, v
