"""Use the same per-step geometry as NAVSIM training."""
import sys
from pathlib import Path
from env.e2e.v4_1.replay import labels, main

if __name__ == '__main__':
    main(Path(sys.argv[1]),sys.argv[2])
