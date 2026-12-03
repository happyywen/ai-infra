
from collections import deque


class BlockAllocator:

    def __init__(self, num_blocks: int) -> None:
        if num_blocks <= 0:
            raise ValueError("num_blocks must be positive")

        self.num_blocks = num_blocks

        self.free_blocks: deque[int] = deque(
            range(num_blocks)
        )

        self.allocated_blocks: set[int] = set()

    def allocate(self, n: int = 1) -> list[int]:
        """
        分配 n 个物理 Block。

        要求：
        1. n 必须大于 0。
        2. 空闲 Block 不足时抛出 MemoryError。
        3. 分配失败不能改变原有状态。
        4. 更新 free_blocks 和 allocated_blocks。
        """

        # TODO 1
        if n <= 0:
            raise ValueError(f"n must > 0, now n = {n}")
        if self.num_free_blocks() < n:
            raise MemoryError(f"not enough free blocks: need {n}, have {self.num_free_blocks()}")
        blocks = [self.free_blocks.popleft() for _ in range(n)]
        self.allocated_blocks.update(blocks)
        return blocks
        
        

    def free(self, block_ids: list[int]) -> None:
        """
        释放指定的物理 Block。

        要求：
        1. Block 必须处于已分配状态。
        2. 不允许重复释放或传入重复 ID。
        3. 非法输入不能造成部分释放。
        4. 将 Block 放回空闲队列。
        """

        # TODO 2
        if len(block_ids) != len(set(block_ids)):
            raise ValueError(f"duplicate block ids in {block_ids}")
        for bid in block_ids:
            if bid not in self.allocated_blocks:
                raise ValueError(f"block {bid} is not allocated")

        for bid in block_ids:
            self.allocated_blocks.remove(bid)
            self.free_blocks.append(bid)
        
        

    def num_free_blocks(self) -> int:

        return len(self.free_blocks)

    def num_used_blocks(self) -> int:

        return len(self.allocated_blocks)

    def utilization(self) -> float:
        """
        返回 Block 使用率，范围为 0~1。
        """
        return self.num_used_blocks() / self.num_blocks
