"""Compatibility entry point for explicit config/checkpoint evaluation.

Historical outputs keep their original provenance; new evaluation uses a new
output directory and content identities rather than a fixed Git HEAD.
"""
from val_curve import main

if __name__ == '__main__':
    main()
