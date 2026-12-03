
import torch
import torch.distributed as dist


def test_broadcast(rank: int) -> None:

    x = torch.tensor(
        [100.0 if rank == 0 else 0.0]
    )

    # TODO 1:
    # 将 Rank 0 的 Tensor 广播给所有进程
    dist.broadcast(x, 0)

    assert x.item() == 100.0


def test_all_reduce(
    rank: int,
    world_size: int,
) -> None:

    x = torch.tensor(
        [float(rank + 1)]
    )

    # TODO 2:
    # 使用 SUM AllReduce
    # 计算所有进程 Tensor 的和
    dist.all_reduce(x, op=dist.ReduceOp.SUM)
    expected = world_size * (world_size + 1) / 2

    assert x.item() == expected


def test_all_gather(
    rank: int,
    world_size: int,
) -> None:

    x = torch.tensor(
        [float(rank), float(rank + 10)]
    )

    outputs = [
        torch.empty_like(x)
        for _ in range(world_size)
    ]

    # TODO 3:
    # 收集所有进程的 Tensor 到 outputs
    dist.all_gather(outputs, x)
    expected = torch.tensor([
        [float(i), float(i + 10)]
        for i in range(world_size)
    ])

    torch.testing.assert_close(
        torch.stack(outputs),
        expected,
    )


def main() -> None:

    dist.init_process_group("gloo")

    try:
        rank = dist.get_rank()
        world_size = dist.get_world_size()

        test_broadcast(rank)
        test_all_reduce(rank, world_size)
        test_all_gather(rank, world_size)

        print(
            f"Rank {rank}: all tests passed.",
            flush=True,
        )

    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
