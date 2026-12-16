#
# nameed_paramters()とstate_dict()の違い
#
import torch
import torch.nn as nn

model = nn.Linear(1, 1)

with torch.no_grad():
    model.weight.fill_(2.0)
    model.bias.fill_(1.0)

print("=== named_parameters() ===")

for name, param in model.named_parameters():
    print(name)
    print("type:", type(param))
    print("requires_grad:", param.requires_grad)

print("\n=== state_dict() ===")

for name, param in model.state_dict().items():
    print(name)
    print("type:", type(param))
    print("requires_grad:", param.requires_grad)