
class BlockTable:

    def __init__(
        self,
        block_size: int,
        physical_blocks: list[int],
    ) -> None:

        self.block_size = block_size
        self.physical_blocks = physical_blocks

    def locate(
        self,
        token_pos: int,
    ) -> tuple[int, int]:
        """
        返回：
            physical_block_id
            offset_in_block
        """

        # TODO:
        # 1. 计算 logical_block_id
        # 2. 计算 offset
        # 3. 查找对应 physical_block_id

        logical_block_id = token_pos // self.block_size
        offset = token_pos % self.block_size
        physical_block_id = self.physical_blocks[logical_block_id]
        return (physical_block_id, offset)


table = BlockTable(
    block_size=4,
    physical_blocks=[5, 1, 7],
)

assert table.locate(0) == (5, 0)
assert table.locate(3) == (5, 3)
assert table.locate(4) == (1, 0)
assert table.locate(7) == (1, 3)
assert table.locate(9) == (7, 1)

print("All tests passed.")
