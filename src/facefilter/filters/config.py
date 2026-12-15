from pathlib import Path

VISUALIZE_FACE_POINTS = False

# Filter assets ship inside the package, next to this file.
_ASSETS = Path(__file__).resolve().parent


def _filter(image: str, annotation: str) -> list[dict]:
    return [{"path": str(_ASSETS / "images" / image),
             "anno_path": str(_ASSETS / "annotations" / annotation),
             "morph": True, "animated": False, "has_alpha": True}]


filters_config = {
    "kaneki": _filter("Kaneki.png", "kaneki-annotation.csv"),
    "anime": _filter("anime.png", "anime_annotations.csv"),
    "ironman": _filter("ironman.png", "ironman-annotation.csv"),
    "samurai": _filter("samurai.png", "samurai-annotation.csv"),
}
