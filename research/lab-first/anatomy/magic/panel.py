"""Build identical overview-plus-detail inputs for vision readers."""

from pathlib import Path

from PIL import Image, ImageOps

WORK = Path(".work")


def render(row):
    img = Image.open(WORK / "candidates" / row["file"]).convert("RGB")
    sheet = Image.new("RGB", (768, 384), (234, 234, 234))
    sheet.paste(ImageOps.pad(img, (384, 384)), (0, 0))
    boxes = row["boxes"][:4]
    size = 384 if len(boxes) == 1 else 192
    for j, (x1, y1, x2, y2, _) in enumerate(boxes):
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        side = round(max(x2 - x1, y2 - y1) * 1.55)
        left = max(0, min(round(cx - side / 2), img.width - side))
        top = max(0, min(round(cy - side / 2), img.height - side))
        patch = img.crop((left, top, left + side, top + side)).resize(
            (size, size), Image.Resampling.LANCZOS
        )
        sheet.paste(patch, (384 + (j % 2) * size, (j // 2) * size))
    return sheet


BASE = (
    "Is there a structural drawing mistake in any visible human hand? Look for incorrect "
    "finger counts, merged or broken fingers, implausible joints, or a malformed hand shape. "
    "Allow natural occlusion, perspective, and drawing style. Answer exactly Yes or No."
)
DETAIL = "The left panel shows one generated image. On the right are enlarged details from the SAME image. "
