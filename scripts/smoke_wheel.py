"""Import datashader_rs from an unpacked wheel and aggregate a few points with it.

    python scripts/smoke_wheel.py DIR
"""

import importlib
import sys
from pathlib import Path


def main(root):
    sys.path.insert(0, str(root))
    import numpy as np

    d = importlib.import_module("datashader_rs")
    importlib.import_module("datashader_rs.gpu")
    assert Path(d.__file__).resolve().is_relative_to(root), d.__file__
    x = np.linspace(0, 1, 10)
    total = d.points_aggregate(x, x, (0.0, 1.0), (0.0, 1.0), 4, 4, "count").sum()
    assert total == 10, total
    print(f"datashader_rs {d.__version__} from {root}: ok")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
