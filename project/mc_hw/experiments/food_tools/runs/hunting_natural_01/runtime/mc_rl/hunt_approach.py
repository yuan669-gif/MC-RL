"""Simplified visual approach labels; readiness remains a separate controller."""
import numpy as np
from mc_rl.hunting import ACTIONS
APPROACH_IDS=(0,3,4,7,8)
def simplify_labels(labels,pitch):
    labels=np.asarray(labels).copy()
    labels[labels==1]=0
    labels[labels==5]=3
    labels[labels==6]=4
    level=labels==9
    labels[level & (np.asarray(pitch)>0)]=7
    labels[level & (np.asarray(pitch)<=0)]=8
    return labels
