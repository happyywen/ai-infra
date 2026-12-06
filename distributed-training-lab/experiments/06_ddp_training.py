
import torch
import torch.distributed as dist

from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import (
    DataLoader,
    TensorDataset,
    DistributedSampler,
)


def main() -> None:
    dist.init_process_group("gloo")

    try:
        rank = dist.get_rank()
        world_size = dist.get_world_size()

        torch.manual_seed(42)

        # 所有 Rank 构造相同的数据集
        x = torch.randn(128, 1)
        y = 3.0 * x + 2.0

        dataset = TensorDataset(x, y)

        # TODO 1:
        # 创建 DistributedSampler
        # 启用 shuffle
        sampler = DistributedSampler(dataset=dataset, shuffle=True)
        # TODO 2:
        # 创建 DataLoader
        # 本地 batch_size = 8
        loader = DataLoader(dataset, shuffle=(sampler is None), sampler=sampler, batch_size=8)
        model = nn.Linear(1, 1)

        # TODO 3:
        # 使用 DDP 包装模型
        ddp_model = DistributedDataParallel(model)
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=0.05,
        )

        loss_fn = nn.MSELoss()

        for epoch in range(10):

            # TODO 4:
            # 调用 sampler.set_epoch()
            sampler.set_epoch(epoch)
            local_loss_sum = 0.0
            local_count = 0

            for batch_x, batch_y in loader:

                # TODO 5:
                # 完成训练循环：
                # zero_grad
                # forward
                # loss
                # backward
                # optimizer.step
                optimizer.zero_grad()
                pred = ddp_model(batch_x)
                loss = loss_fn(pred, batch_y)
                loss.backward()
                local_loss_sum += (
                    loss.item() * batch_x.size(0)
                )

                local_count += batch_x.size(0)
                optimizer.step()

            stats = torch.tensor(
                [local_loss_sum, local_count],
                dtype=torch.float64,
            )

            # TODO 6:
            # 使用 AllReduce 汇总各 Rank
            # 的 Loss Sum 和样本数量
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            global_loss = (
                stats[0] / stats[1]
            ).item()

            if rank == 0:
                print(
                    f"Epoch {epoch}: "
                    f"loss={global_loss:.6f}",
                    flush=True,
                )

        print(
            f"Rank {rank}: "
            f"weight={model.weight.item():.4f}, "
            f"bias={model.bias.item():.4f}",
            flush=True,
        )

    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
