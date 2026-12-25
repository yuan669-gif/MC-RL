"""Route-4 custom agent: current teacher plus learned Opening BC selector.

The learned component replaces only the Opening choice (scan/wood/explore).
The frozen teacher continues to provide HomeShaft, HuntLine and safety rules.
This is an honest hybrid, not an end-to-end learned day policy.
"""
from pathlib import Path
import sys
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def _load_student(path):
    from expert_bc_model import ExpertBC
    data = torch.load(path, map_location='cpu', weights_only=True)
    cfg = data['config']
    model = ExpertBC(cfg['dims'], cfg['actions'], hidden=cfg['hidden'],
                     input_hidden=cfg['input_hidden'])
    model.load_state_dict(data['state_dict'], strict=True)
    model.eval()
    mean = torch.as_tensor(data['mean']['opening'], dtype=torch.float32)
    std = torch.as_tensor(data['std']['opening'], dtype=torch.float32)

    def student(vec, mask):
        x = (torch.as_tensor(vec, dtype=torch.float32) - mean) / std
        m = torch.as_tensor(mask, dtype=torch.bool)
        with torch.no_grad():
            logits = model(0, x)
            logits = logits.masked_fill(~m, torch.finfo(logits.dtype).min)
            return int(logits.argmax().item())

    return student


def build(path):
    for folder in (ROOT, ROOT / 'experiments' / 'hunt_20261214', HERE):
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    from open_scan import controller
    from student_opening import selector

    base = controller()
    student = _load_student(path)

    class StudentDay(base):
        def __init__(self):
            super().__init__()
            self.opening = selector(None, student)
            self.opening.goal = self.log_target

    return StudentDay


def make_agent(path):
    from joint_night import LocalAgent

    cls = build(path)

    class EpisodeAgent(LocalAgent):
        def reset(self, *args, **kwargs):
            self.env = None

    return EpisodeAgent(cls)
