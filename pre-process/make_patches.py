"""Cut equally sized, labelled patches from the original powder-bed (PB) images.

For every original image:
  1. load the image,
  2. parse its XML annotation into defect boxes (images without XML are defect-free),
  3. divide the powder bed into 128 x 128 patches at fixed positions,
  4. label each patch: 1 = defect, 0 = no overlap with any box, otherwise excluded,
  5. store the patches and their labels.

Output, in data/patches/PB_128/:
  patches.npy  uint8 array, shape (N, 128, 128)
  labels.csv   one row per patch, in the same order as patches.npy
  preview.png  example images with the labels drawn on top

Run from anywhere:  .venv/bin/python pre-process/make_patches.py
"""
import csv
import os
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
img_path = os.environ.get("IMG_PATH", "")  # set in .env, see .env.example
SOURCE = Path(img_path)
OUT = ROOT / "data" / "patches" / "PB_128"

WIDTH, HEIGHT = 1280, 1024
PATCH = 128
# Patch corners. They cover the powder bed only: no walls, top rail or bottom glare.
# The camera is fixed, so the same positions work for every build.
XS = np.linspace(256, WIDTH - PATCH, 8).round().astype(int)
YS = np.linspace(168, 772, 6).round().astype(int)

# A patch is a defect if boxes cover at least this fraction of the patch ...
MIN_PATCH_COVERED = 0.20
# ... or if it contains at least this fraction of one box (this keeps small defects).
MIN_BOX_INSIDE = 0.50


def read_boxes(xml_path):
    """Return [(xmin, ymin, xmax, ymax), ...], or None if any box is unusable."""
    boxes = []
    for obj in ET.parse(xml_path).getroot().iter("object"):
        box = obj.find("bndbox")
        x0, y0, x1, y1 = (int(float(box.find(k).text)) for k in ("xmin", "ymin", "xmax", "ymax"))
        if not (0 <= x0 < x1 <= WIDTH and 0 <= y0 < y1 <= HEIGHT):
            return None
        boxes.append((x0, y0, x1, y1))
    return boxes or None


def label_patch(x, y, boxes, mask):
    """Return (label, fraction of patch covered). Label None means ambiguous."""
    covered = float(mask[y:y + PATCH, x:x + PATCH].mean())
    if covered == 0:
        return 0, covered
    if covered >= MIN_PATCH_COVERED:
        return 1, covered
    for x0, y0, x1, y1 in boxes:
        inside = max(0, min(x1, x + PATCH) - max(x0, x)) * max(0, min(y1, y + PATCH) - max(y0, y))
        if inside >= MIN_BOX_INSIDE * (x1 - x0) * (y1 - y0):
            return 1, covered
    return None, covered


def label_image(boxes):
    """Label every grid position of one image: [(x, y, label, covered), ...]."""
    mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
    for x0, y0, x1, y1 in boxes:
        mask[y0:y1, x0:x1] = True  # a mask counts overlapping boxes only once
    return [(int(x), int(y), *label_patch(x, y, boxes, mask)) for y in YS for x in XS]


def load_image(path):
    image = np.asarray(Image.open(path).convert("L"))
    if image.shape != (HEIGHT, WIDTH):
        raise ValueError(f"{path.name}: expected {WIDTH}x{HEIGHT}, got {image.shape[::-1]}")
    return image


def save_preview(labelled, path):
    """Two defect images per build: red = 1, green = 0, yellow = excluded, white = box."""
    colours = {1: "red", 0: "lime", None: "yellow"}
    by_build = {}
    for image_path, boxes, patches in labelled:
        if boxes:
            by_build.setdefault(image_path.name.split("_")[0], []).append((image_path, boxes, patches))
    sheet = Image.new("RGB", (2 * 960, len(by_build) * 768))
    for row, items in enumerate(by_build.values()):
        for col, item in enumerate((items[len(items) // 3], items[2 * len(items) // 3])):
            image = Image.open(item[0]).convert("RGB")
            draw = ImageDraw.Draw(image)
            for x, y, label, _ in item[2]:
                draw.rectangle((x + 3, y + 3, x + PATCH - 4, y + PATCH - 4), outline=colours[label], width=2)
            for box in item[1]:
                draw.rectangle(box, outline="white", width=2)
            sheet.paste(image.resize((960, 768)), (col * 960, row * 768))
    sheet.save(path)


def main():
    if not img_path or not (SOURCE / "PB").is_dir() or not (SOURCE / "PB_label").is_dir():
        raise SystemExit("Set IMG_PATH in .env to the folder that contains PB/ and PB_label/ (see .env.example)")

    labelled, skipped = [], []
    for image_path in sorted((SOURCE / "PB").glob("*.jpg")):
        xml_path = SOURCE / "PB_label" / f"{image_path.stem}.xml"
        boxes = read_boxes(xml_path) if xml_path.exists() else []
        if boxes is None:
            skipped.append(image_path.name)
            continue
        labelled.append((image_path, boxes, label_image(boxes)))

    rows, jobs = [], []
    excluded = missed_boxes = total_boxes = 0
    for image_path, boxes, patches in labelled:
        build, layer = image_path.stem.split("_")[:2]
        keep = [p for p in patches if p[2] is not None]
        excluded += len(patches) - len(keep)
        positives = [(x, y) for x, y, label, _ in keep if label == 1]
        for x0, y0, x1, y1 in boxes:
            total_boxes += 1
            missed_boxes += not any(x0 < x + PATCH and x < x1 and y0 < y + PATCH and y < y1
                                    for x, y in positives)
        jobs.append((image_path, len(rows), keep))
        rows += [(image_path.name, build, int(layer), x, y, label, round(covered, 4))
                 for x, y, label, covered in keep]

    OUT.mkdir(parents=True, exist_ok=True)
    store = np.lib.format.open_memmap(OUT / "patches.npy", mode="w+", dtype=np.uint8,
                                      shape=(len(rows), PATCH, PATCH))

    def cut(job):
        image_path, start, keep = job
        image = load_image(image_path)
        for i, (x, y, _, _) in enumerate(keep):
            store[start + i] = image[y:y + PATCH, x:x + PATCH]

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(cut, jobs))
    store.flush()

    with open(OUT / "labels.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "build", "layer", "x", "y", "label", "covered"])
        writer.writerows(rows)
    save_preview(labelled, OUT / "preview.png")

    print(f"{len(labelled)} images used, skipped for unusable boxes: {skipped}")
    for build in sorted({r[1] for r in rows}):
        labels = [r[5] for r in rows if r[1] == build]
        print(f"  {build}: {labels.count(1):>6} defect, {labels.count(0):>6} clean")
    print(f"  total: {len(rows)} patches kept, {excluded} ambiguous patches excluded")
    print(f"  {missed_boxes} of {total_boxes} boxes touch no defect patch (off the grid or split up)")
    print(f"Saved to {OUT}")


if __name__ == "__main__":
    main()
