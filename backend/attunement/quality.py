"""Decode, sanity-check, and normalise the uploaded photo."""
from __future__ import annotations

import io
from dataclasses import dataclass

from PIL import Image, ImageFilter, ImageOps, ImageStat, UnidentifiedImageError

ALLOWED_FORMATS = {"JPEG", "MPO", "PNG", "WEBP"}  # MPO: multi-frame JPEG from phones and cameras
MAX_PIXELS = 40_000_000
MAX_SIDE = 1024
_LAPLACIAN = ImageFilter.Kernel((3, 3), [0, 1, 0, 1, -4, 1, 0, 1, 0], scale=1, offset=128)


class PhotoError(ValueError):
    """The photo cannot be used; the message is safe to show to the user."""


@dataclass(frozen=True)
class Photo:
    jpeg: bytes  # resized, orientation-corrected JPEG handed to the emotion model
    width: int
    height: int
    sharpness: float
    brightness: float


def sharpness_score(image: Image.Image) -> float:
    """Edge strength of the sharpest parts of the photo. Low means blurry.

    The photo is scored in tiles (variance of the Laplacian per tile) and the sharpest tenth is
    averaged, so a crisp face in front of a plain wall is not mistaken for a blurry photo.
    """
    grey = image.convert("L")
    grey.thumbnail((512, 512))
    edges = grey.filter(_LAPLACIAN)
    tile = max(16, min(edges.size) // 8)
    scores = []
    for top in range(1, edges.height - tile, tile):  # start at 1: the kernel has no neighbours at the border
        for left in range(1, edges.width - tile, tile):
            scores.append(ImageStat.Stat(edges.crop((left, top, left + tile, top + tile))).var[0])
    if not scores:
        return float(ImageStat.Stat(edges).var[0])
    scores.sort(reverse=True)
    best = scores[: max(1, len(scores) // 10)]
    return float(sum(best) / len(best))


def prepare_photo(data: bytes, blur_threshold: float = 0.0) -> Photo:
    try:
        image = Image.open(io.BytesIO(data))
        if image.format not in ALLOWED_FORMATS:
            raise PhotoError("Choose a JPEG, PNG, or WebP photo up to 10 MB.")
        if image.width * image.height > MAX_PIXELS:  # checked before decoding, which is what costs memory
            raise PhotoError("That photo’s dimensions are too large. Use one under 40 megapixels.")
        image.load()
    except PhotoError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise PhotoError("Couldn’t read that photo. Choose a JPEG, PNG, or WebP image.") from None

    image = ImageOps.exif_transpose(image)
    if image.mode.startswith("I"):  # 16- and 32-bit greyscale: scale down to 8 bits
        image = image.convert("I").point(lambda value: value * (1 / 256)).convert("L")
    if image.mode in ("RGBA", "LA", "P"):
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.getchannel("A"))
        image = background
    else:
        image = image.convert("RGB")
    if min(image.size) < 32:
        raise PhotoError("That photo is too small. Use one at least 32 pixels on each side.")

    brightness = float(ImageStat.Stat(image.convert("L")).mean[0])
    sharpness = sharpness_score(image)
    if brightness < 12:
        raise PhotoError("That photo is too dark to read an expression. Try again with more light.")
    if blur_threshold > 0 and sharpness < blur_threshold:
        raise PhotoError("That photo looks too blurry to read an expression. Hold still and retake it.")

    image.thumbnail((MAX_SIDE, MAX_SIDE))
    out = io.BytesIO()
    image.save(out, format="JPEG", quality=88)
    return Photo(out.getvalue(), image.width, image.height, round(sharpness, 1), round(brightness, 1))
