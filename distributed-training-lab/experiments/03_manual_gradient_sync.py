
import torch
import torch.distributed as dist
from torch import nn


def sync_gradients(model: nn.Module) -> None:
    """
    对模型所有参数的梯度进行 AllReduce。

    本实验假设所有 Rank 都使用相同模型结构，
    并且所有可训练参数均参与反向传播。
    """

    world_size = dist.get_world_size()

    for param in model.parameters():

        # TODO 1:
        # 使用 AllReduce SUM 同步 param.grad
        if param.grad is None:
            continue
        dist.all_reduce(param.grad, dist.ReduceOp.SUM)

        # TODO 2:
        # 将梯度除以 world_size
        with torch.no_grad():
            param.grad.div_(world_size)



def main() -> None:

    dist.init_process_group("gloo")

    try:
        rank = dist.get_rank()

        assert dist.get_world_size() == 2

        model = nn.Linear(
            1, 1, bias=False
        )

        with torch.no_grad():
            model.weight.fill_(1.0)

        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=0.1,
        )

        loss_fn = nn.MSELoss()

        if rank == 0:
            x = torch.tensor([[1.0]])
            y = torch.tensor([[2.0]])
        else:
            x = torch.tensor([[2.0]])
            y = torch.tensor([[6.0]])

        optimizer.zero_grad()

        pred = model(x)
        loss = loss_fn(pred, y)

        loss.backward()

        print(
            f"Rank {rank}: "
            f"local_grad={model.weight.grad.item():.4f}",
            flush=True,
        )

        # TODO 3:
        # 调用 sync_gradients
        # sync_gradients(model)

        print(
            f"Rank {rank}: "
            f"synced_grad={model.weight.grad.item():.4f}",
            flush=True,
        )

        optimizer.step()

        print(
            f"Rank {rank}: "
            f"weight={model.weight.item():.4f}",
            flush=True,
        )

        # TODO 4:
        # 使用 assert_close 验证更新后的权重为 1.9
        # torch.testing.assert_close(
        #     model.weight,
        #     torch.tensor([[1.9]], dtype=model.weight.dtype),
        # )

    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
