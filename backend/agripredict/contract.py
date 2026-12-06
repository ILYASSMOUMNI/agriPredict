from PIL import Image

CLASSES = {
    "healthy": "Feuille saine",
    "early_blight": "Alternariose",
    "late_blight": "Mildiou",
    "leaf_mold": "Moisissure des feuilles",
}
IMAGE_SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def model_crop(image: Image.Image) -> Image.Image:
    """Resize the shorter side to 256, then take a centered square crop."""
    width, height = image.size
    scale = 256 / min(width, height)
    image = image.resize(
        (round(width * scale), round(height * scale)), Image.Resampling.BILINEAR
    )
    left = (image.width - IMAGE_SIZE) // 2
    top = (image.height - IMAGE_SIZE) // 2
    return image.crop((left, top, left + IMAGE_SIZE, top + IMAGE_SIZE))

