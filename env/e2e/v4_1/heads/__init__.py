"""Resolve the shared pure torch planner modules without detector registration."""
from pathlib import Path

__path__ = [str(Path(__file__).resolve().parents[4] / 'mmdet3d/models/fbbev/planner_head')]
