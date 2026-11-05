import torch
import torch.nn as nn

model = nn.Linear(1, 1)

with torch.no_grad():
    model.weight.fill_(3.0)
    model.bias.fill_(2.0)

x = torch.tensor([[4.0]])

y = model(x)

print(y.item())