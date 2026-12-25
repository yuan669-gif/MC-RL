import warnings
warnings.filterwarnings("ignore", message=".*np\.(bool|int|float).*deprecated.*")
import numpy as _np
for _name, _type in (
    ("bool", bool),
    ("int", int),
    ("float", float),
    ("object", object),
    ("str", str),
    ("complex", complex),
):
    if not hasattr(_np, _name):
        setattr(_np, _name, _type)
