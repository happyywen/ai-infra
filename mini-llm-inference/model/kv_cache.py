
import torch


KVCache = tuple[torch.Tensor, torch.Tensor]


class StaticKVCache:

    def __init__(
        self,
        batch_size: int,
        max_seq_len: int,
        hidden_size: int,
        device: torch.device | str,
        dtype: torch.dtype = torch.float32,
    ) -> None:

        self.max_seq_len = max_seq_len
        self.length = 0

        self.k_cache = torch.empty(
            batch_size,
            max_seq_len,
            hidden_size,
            device=device,
            dtype=dtype,
        )

        self.v_cache = torch.empty_like(
            self.k_cache
        )

    def update(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> KVCache:

        new_len = k.shape[1]

        start = self.length
        end = start + new_len

        if end > self.max_seq_len:
            raise RuntimeError(
                "KV Cache capacity exceeded"
            )

        # TODO 1:
        # 将新的 K、V 写入 [start:end]
        # 不使用 torch.cat
        self.k_cache[:, start : end] = k
        self.v_cache[:, start : end] = v
        # TODO 2:
        # 更新 self.length
        self.length = end
        # TODO 3:
        # 返回当前有效的 K、V

        return self.get()

    def get(self) -> KVCache:

        # TODO 4:
        # 返回有效缓存区域
        # 而不是整个预分配 Tensor

        return (self.k_cache[: , : self.length], self.v_cache[: , : self.length], )

    def reset(self) -> None:

        self.length = 0
