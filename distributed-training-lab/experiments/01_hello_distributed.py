import os

import torch
import torch.distributed as dist


def main() -> None:

    # print("MY_ENV:", {k: os.environ.get(k) for k in
    #     ("MASTER_ADDR","MASTER_PORT","RANK","WORLD_SIZE","LOCAL_RANK")}, flush=True)
    dist.init_process_group(
        backend="gloo"
    )

    try:
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ["LOCAL_RANK"])

        print(
            f"PID={os.getpid()}, "
            f"Rank={rank}, "
            f"Local Rank={local_rank}, "
            f"World Size={world_size}",
            flush=True,
        )

        x = torch.tensor(
            [rank + 1],
            dtype=torch.float32,
        )

        print(
            f"Rank {rank}: before={x.tolist()}",
            flush=True,
        )

        dist.all_reduce(
            x,
            op=dist.ReduceOp.SUM,
        )

        print(
            f"Rank {rank}: after={x.tolist()}",
            flush=True,
        )

    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()


"""
torchrun --standalone --nproc-per-node=2 01_hello.py
│
├─ torchrun 起 LocalElasticAgent
│    ├─ 选一个随机端口 P（38529），rank0 在本机开 TCPStore server
│    └─ spawn 两个子进程:
│         worker0: env{RANK=0, LOCAL_RANK=0, WORLD_SIZE=2, MASTER_ADDR=<host>, MASTER_PORT=P}
│         worker1: env{RANK=1, LOCAL_RANK=1, ...}
│
├─ 两个 worker 并发执行脚本
│    ├─ init_process_group("gloo")
│    │    ├─ 读 env:// → (MASTER_ADDR, MASTER_PORT, RANK, WORLD_SIZE)
│    │    ├─ 连 TCPStore（rank1 连 rank0）
│    │    ├─ 握手：确认所有 rank 到齐
│    │    └─ 建立 gloo 通信组  ← 所有 rank 到这里才放行
│    │
│    ├─ print before（顺序随机）
│    ├─ all_reduce(x, SUM)   ← 全局同步点
│    ├─ print after（都是 [3.0]）
│    └─ destroy_process_group
│
└─ 两个子进程退出，torchrun 退出码 0
"""