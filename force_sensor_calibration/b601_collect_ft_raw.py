#!/usr/bin/env python3
"""Direct-file compatibility entry for the implementation document."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from force_sensor_calibration.collect import main
if __name__ == "__main__":
    raise SystemExit(main())
