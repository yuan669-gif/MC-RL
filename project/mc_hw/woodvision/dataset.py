"""Dataset reading, label validation and conservative image augmentation."""
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance

import torch
from torch.utils.data import Dataset

from .config import CLASSES, DATA_ROOT, IMAGE_SIZE

ACCEPTED_REVIEW = {'verified', 'manual_reviewed', 'teacher_geometry'}


def read_jsonl(path):
    rows = []
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def clamp_box(box, size=IMAGE_SIZE):
    x1, y1, x2, y2 = [float(v) for v in box]
    x1, x2 = sorted((max(0.0, min(size, x1)), max(0.0, min(size, x2))))
    y1, y2 = sorted((max(0.0, min(size, y1)), max(0.0, min(size, y2))))
    return [x1, y1, x2, y2]


def valid_box(box):
    x1, y1, x2, y2 = box
    return x2 - x1 >= 1.0 and y2 - y1 >= 1.0


def mirror_box(box, size=IMAGE_SIZE):
    x1, y1, x2, y2 = box
    return [size - x2, y1, size - x1, y2]


def shift_box(box, dx, dy, size=IMAGE_SIZE):
    x1, y1, x2, y2 = box
    return clamp_box([x1 + dx, y1 + dy, x2 + dx, y2 + dy], size)


def scale_image_and_boxes(image, boxes, scale, size=IMAGE_SIZE):
    """Scale about the image center, center-cropping or edge-padding to size."""
    w, h = image.size
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = image.resize((nw, nh), Image.BILINEAR)
    canvas = Image.new('RGB', (size, size), tuple(resized.getpixel((0, 0))))
    if nw >= size:
        left = (nw - size) // 2
        ox = -left
        crop_x = (left, left + size)
    else:
        left = (size - nw) // 2
        ox = left
        crop_x = None
    if nh >= size:
        top = (nh - size) // 2
        oy = -top
        crop_y = (top, top + size)
    else:
        top = (size - nh) // 2
        oy = top
        crop_y = None
    if crop_x is not None and crop_y is not None:
        canvas = resized.crop((crop_x[0], crop_y[0], crop_x[1], crop_y[1]))
    elif crop_x is not None:
        canvas.paste(resized.crop((crop_x[0], 0, crop_x[1], nh)), (0, top))
    elif crop_y is not None:
        canvas.paste(resized.crop((0, crop_y[0], nw, crop_y[1])), (left, 0))
    else:
        canvas.paste(resized, (left, top))
    if len(boxes):
        out = []
        for b in boxes:
            x1, y1, x2, y2 = [float(v) for v in b]
            out.append(clamp_box([x1 * scale + ox, y1 * scale + oy,
                                  x2 * scale + ox, y2 * scale + oy], size))
        boxes = np.asarray(out, dtype=np.float32)
    return canvas, boxes


def rows_for_split(rows, split):
    return [r for r in rows if r.get('split') == split and r.get('review') in ACCEPTED_REVIEW]


class WoodDataset(Dataset):
    def __init__(self, rows, root=DATA_ROOT, split='train', augment=False, every_n=1, limit=None):
        self.root = Path(root)
        rows = rows_for_split(rows, split)
        if every_n > 1:
            rows = rows[::every_n]
        if limit is not None:
            rows = rows[:limit]
        self.rows = rows
        self.split = split
        self.augment = bool(augment and split == 'train')

    def __len__(self):
        return len(self.rows)

    def _load(self, row):
        path = self.root / row['image']
        image = Image.open(path).convert('RGB')
        if image.size != (IMAGE_SIZE, IMAGE_SIZE):
            image = image.resize((IMAGE_SIZE, IMAGE_SIZE))
        boxes = [clamp_box(o['xyxy']) for o in row.get('objects', [])]
        labels = [CLASSES.index(o['kind']) for o in row.get('objects', [])]
        boxes = [b for b in boxes if valid_box(b)]
        # Keep label alignment after dropping degenerate boxes.
        keep = [i for i, b in enumerate(
            [clamp_box(o['xyxy']) for o in row.get('objects', [])]) if valid_box(b)]
        labels = [labels[i] for i in keep]
        return image, np.asarray(boxes, dtype=np.float32).reshape(-1, 4), np.asarray(labels, dtype=np.int64)

    def __getitem__(self, index):
        row = self.rows[index]
        image, boxes, labels = self._load(row)
        if self.augment:
            if random.random() < 0.5:
                image = image.transpose(Image.FLIP_LEFT_RIGHT)
                boxes = np.asarray([mirror_box(b) for b in boxes], dtype=np.float32)
            if random.random() < 0.35:
                image, boxes = scale_image_and_boxes(image, boxes, random.uniform(0.85, 1.15))
            if random.random() < 0.6:
                # small translation and crop/refill; boxes are clipped like a real crop
                dx = random.choice([-8, -4, 0, 4, 8])
                dy = random.choice([-8, -4, 0, 4, 8])
                canvas = Image.new('RGB', (IMAGE_SIZE, IMAGE_SIZE), tuple(image.getpixel((0, 0))))
                canvas.paste(image, (dx, dy))
                image = canvas
                boxes = np.asarray([shift_box(b, dx, dy) for b in boxes], dtype=np.float32)
            if random.random() < 0.7:
                image = ImageEnhance.Brightness(image).enhance(random.uniform(0.7, 1.3))
                image = ImageEnhance.Contrast(image).enhance(random.uniform(0.7, 1.3))
            if random.random() < 0.2:
                arr = np.asarray(image, dtype=np.int16)
                arr += np.random.randint(-12, 13, size=arr.shape, dtype=np.int16)
                image = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        keep = [i for i, b in enumerate(boxes) if valid_box(b)]
        if len(keep) != len(boxes):
            boxes = boxes[keep]
            labels = labels[keep]
        return dict(image=torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0).permute(2, 0, 1),
                    boxes=torch.from_numpy(boxes), labels=torch.from_numpy(labels), row=row)


def collate(batch):
    images = torch.stack([b['image'] for b in batch], dim=0)
    return dict(images=images,
                targets=[dict(boxes=b['boxes'], labels=b['labels']) for b in batch],
                rows=[b['row'] for b in batch])
