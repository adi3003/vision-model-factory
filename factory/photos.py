"""Read photos safely, and describe them with a few numbers."""
import io

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from factory.problem import Problem

MOST_BYTES = 15_000_000
MOST_PIXELS = 60_000_000             # a small file can hold a picture that fills the whole memory
LONGEST_SIDE = 2560                  # larger photos are made smaller. The model sees at most 960 pixels


def read_photo(content: bytes, name: str = "The photo") -> Image.Image:
    """Check a file and return the picture, turned the right way. Everything else in the file, such as the place where it was taken, is left out."""
    if not content:
        raise Problem(f"{name} is empty.")
    if len(content) > MOST_BYTES:
        raise Problem(f"{name} is larger than {MOST_BYTES // 1_000_000} MB.", 413)
    try:
        image = Image.open(io.BytesIO(content), formats=("JPEG", "PNG", "WEBP"))
        if image.width * image.height > MOST_PIXELS:
            raise Problem(f"{name} has too many pixels.", 413)
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.info = {}              # comments of the camera and the like
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        raise Problem(f"{name} is not a JPG, PNG or WebP picture that I can read.")
    if min(image.size) < 32:
        raise Problem(f"{name} is too small. It needs at least 32 x 32 pixels.")
    image.thumbnail((LONGEST_SIDE, LONGEST_SIDE))
    return image


def as_jpg(image: Image.Image) -> bytes:
    output = io.BytesIO()
    image.save(output, "JPEG", quality=92)
    return output.getvalue()


def fingerprint(image: Image.Image) -> str:
    """64 answers to the question "is this place brighter than the one to its right?" (dHash), as 16 letters.

    The same photo in another size or with other compression gives nearly the same answers.
    """
    small = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.BOX), np.int16)
    bits = (small[:, :-1] > small[:, 1:]).flatten()
    return f"{int(''.join('1' if bit else '0' for bit in bits), 2):016x}"


def difference(one: str, other: str) -> int:
    """How many of the 64 answers are different."""
    return (int(one, 16) ^ int(other, 16)).bit_count()


def describe(image: Image.Image) -> dict[str, float]:
    """Brightness, contrast and sharpness. If these change, the photos of the users are not like the training photos any more."""
    grey = image.convert("L")
    grey.thumbnail((640, 640))       # one size for all, or a large photo would always look less sharp
    values = np.asarray(grey, np.float32)
    # The edge strength of every point: 4 times the point minus its four neighbours (Laplace). Blurred photos have weak edges.
    edges = 4 * values[1:-1, 1:-1] - values[:-2, 1:-1] - values[2:, 1:-1] - values[1:-1, :-2] - values[1:-1, 2:]
    return {"brightness": round(float(values.mean()), 2), "contrast": round(float(values.std()), 2), "sharpness": round(float(edges.std()), 2)}
