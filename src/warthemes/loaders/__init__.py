from .base import Loader
from .presidency import PresidencyLoader

ALL_LOADERS: dict[str, type[Loader]] = {cls.source: cls for cls in [PresidencyLoader]}
