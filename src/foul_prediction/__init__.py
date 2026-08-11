"""Pose-based prediction of post-foul referee decisions.

Reconstruction of the pipeline described in the COMP4471 report; see README.
"""
from .features import FeatureConfig
from .model import CLASSES, FoulLSTM

__all__ = ["FeatureConfig", "FoulLSTM", "CLASSES"]
