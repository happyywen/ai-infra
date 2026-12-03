import pytest

from memory.block_allocator import BlockAllocator


def test_allocate_and_free() -> None:
    allocator = BlockAllocator(8)

    blocks = allocator.allocate(3)

    assert len(blocks) == 3
    assert len(set(blocks)) == 3
    assert allocator.num_free_blocks() == 5
    assert allocator.num_used_blocks() == 3

    allocator.free(blocks)

    assert allocator.num_free_blocks() == 8
    assert allocator.num_used_blocks() == 0


def test_out_of_memory() -> None:
    allocator = BlockAllocator(4)

    allocator.allocate(3)

    with pytest.raises(MemoryError):
        allocator.allocate(2)

    assert allocator.num_free_blocks() == 1
    assert allocator.num_used_blocks() == 3


def test_reuse() -> None:
    allocator = BlockAllocator(4)

    blocks = allocator.allocate(4)
    allocator.free(blocks)

    new_blocks = allocator.allocate(4)

    assert set(new_blocks) == set(blocks)


def test_utilization() -> None:
    allocator = BlockAllocator(8)

    allocator.allocate(2)

    assert allocator.utilization() == 0.25

def test_refree() -> None:
    allocator = BlockAllocator(2)

    blocks = allocator.allocate(1)
    allocator.free(blocks)

    allocator.free(blocks)

    assert allocator.num_free_blocks() == 2
    assert allocator.num_used_blocks() == 0


