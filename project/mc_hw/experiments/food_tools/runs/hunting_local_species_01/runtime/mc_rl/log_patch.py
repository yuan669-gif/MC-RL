from torch import nn
def make_log_detector():
 return nn.Sequential(nn.Conv2d(3,24,3),nn.ReLU(),nn.Conv2d(24,24,3),nn.ReLU(),nn.Conv2d(24,16,3),nn.ReLU(),nn.Conv2d(16,1,3))
