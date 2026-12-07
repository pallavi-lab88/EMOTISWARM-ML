"""OCC-inspired computational emotion modeling and blending package."""

from src.emotions.emotion_blending import EmotionBlender
from src.emotions.occ_model import EMOTION_COLORS, EMOTION_NAMES, OCCEmotionModel

__all__ = ["EMOTION_COLORS", "EMOTION_NAMES", "OCCEmotionModel", "EmotionBlender"]
