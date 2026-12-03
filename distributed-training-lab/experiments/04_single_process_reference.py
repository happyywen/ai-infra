import torch
from torch import nn


model = nn.Linear(1, 1, bias=False)

with torch.no_grad():
    model.weight.fill_(1.0)

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.1,
)

x = torch.tensor([[1.0], [2.0]])
y = torch.tensor([[2.0], [6.0]])

optimizer.zero_grad()

loss = nn.MSELoss()(model(x), y)
loss.backward()

print("Gradient:", model.weight.grad.item())

optimizer.step()

print("Weight:", model.weight.item())