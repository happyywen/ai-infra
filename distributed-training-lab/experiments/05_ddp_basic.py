
import torch
import torch.distributed as dist

from torch import nn
from torch.nn.parallel import DistributedDataParallel


def main() -> None:

    dist.init_process_group("gloo")

    try:
        rank = dist.get_rank()
        world_size = dist.get_world_size()

        assert world_size == 2

        model = nn.Linear(
            1, 1, bias=False
        )

        with torch.no_grad():
            model.weight.fill_(1.0 + rank)

        # TODO 1:
        # 使用 DistributedDataParallel 包装 model

        print(
            f"Rank {rank} before DDP: "
            f"{model.weight.item()}",
            flush=True,
        )
        ddp_model = DistributedDataParallel(model)
        print(
            f"Rank {rank} after DDP: "
            f"{model.weight.item()}",
            flush=True,
        )
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=0.1,
        )

        if rank == 0:
            x = torch.tensor([[1.0]])
            y = torch.tensor([[2.0]])
        else:
            x = torch.tensor([[2.0]])
            y = torch.tensor([[6.0]])

        optimizer.zero_grad()

        # TODO 2:
        # 使用 DDP 包装后的模型进行前向传播
        pred = ddp_model(x)
        # TODO 3:
        # 计算 MSELoss 并执行 backward
        loss = nn.MSELoss()(pred, y)
        loss.backward()
        # TODO 4:
        # 打印同步后的梯度
        print(
            f"Rank {rank}: "
            f"grad={model.weight.grad.item()}",
            flush=True,
        )
        # 执行 optimizer.step()
        optimizer.step()
        # TODO 5:
        # 验证更新后的权重为 1.9
        print(f"Rank {rank}: "
              "Weight:", model.weight)

    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
