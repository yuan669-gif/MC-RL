from torch import nn
def make_attack_gate():
 return nn.Sequential(nn.Conv2d(3,16,5,stride=2),nn.ReLU(),
  nn.Conv2d(16,32,3,stride=2),nn.ReLU(),nn.Conv2d(32,32,3,stride=2),nn.ReLU(),
  nn.Flatten(),nn.Linear(32*6*6,64),nn.ReLU(),nn.Linear(64,1))
