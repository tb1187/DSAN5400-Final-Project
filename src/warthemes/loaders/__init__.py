from .base import Loader
from .chronicling_america import ChroniclingAmericaLoader
from .guardian import GuardianLoader
from .gutenberg import GutenbergLoader
from .lyrics import LyricsLoader
from .presidency import PresidencyLoader

ALL_LOADERS: dict[str, type[Loader]] = {
    cls.source: cls
    for cls in [
        PresidencyLoader,
        GutenbergLoader,
        LyricsLoader,
        ChroniclingAmericaLoader,
        GuardianLoader,
    ]
}
