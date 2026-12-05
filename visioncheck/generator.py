from __future__ import annotations

import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PALETTE = {
    "red": (220, 65, 65),
    "blue": (65, 125, 220),
    "green": (65, 165, 105),
    "yellow": (235, 190, 55),
    "purple": (145, 95, 190),
}

SHELF_NAMES = ["Top shelf", "Middle shelf", "Bottom shelf"]

# Each shelf has a visible category label. Products keep the category of the
# shelf where they belong, even if the generator moves one to another shelf.
ROW_CATEGORIES = ["DRINKS", "SNACKS", "HOUSEHOLD"]


def _font(size=18):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def make_sample(sample_id: int, out_dir: str | Path, seed: int | None = None):
    """Create a synthetic shelf image and derive answers from its scene graph."""
    rng = random.Random(seed if seed is not None else sample_id)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, cols = 3, 6
    scene: list[list[str | None]] = []
    product_categories: list[list[str | None]] = []

    for r in range(rows):
        colour_row = []
        category_row = []
        for _ in range(cols):
            colour = None if rng.random() < 0.19 else rng.choice(list(PALETTE))
            colour_row.append(colour)
            category_row.append(ROW_CATEGORIES[r] if colour is not None else None)
        scene.append(colour_row)
        product_categories.append(category_row)

    # Move exactly one product to a different shelf. Its printed category
    # remains unchanged, making the mismatch visible in the generated image.
    occupied = [(r, c) for r in range(rows) for c in range(cols) if scene[r][c]]
    source_r, source_c = rng.choice(occupied)
    original_colour = scene[source_r][source_c]
    original_category = product_categories[source_r][source_c]

    other_rows = [r for r in range(rows) if r != source_r]
    rng.shuffle(other_rows)
    target = next(
        ((r, c) for r in other_rows for c in range(cols) if scene[r][c] is None),
        None,
    )

    misplaced = None
    if target is None:
        # Guarantee a visible empty slot on another shelf so every sample
        # contains one unambiguous, image-verifiable misplaced product.
        target_r = other_rows[0]
        target_c = rng.randrange(cols)
        scene[target_r][target_c] = None
        product_categories[target_r][target_c] = None
        target = (target_r, target_c)

    target_r, target_c = target
    scene[source_r][source_c] = None
    product_categories[source_r][source_c] = None
    scene[target_r][target_c] = original_colour
    product_categories[target_r][target_c] = original_category
    misplaced = {
        "colour": original_colour,
        "category": original_category,
        "row": target_r,
        "col": target_c,
    }

    counts = {
        colour: sum(cell == colour for row in scene for cell in row)
        for colour in PALETTE
    }
    empty_rows = [
        SHELF_NAMES[r]
        for r, row in enumerate(scene)
        if all(cell is None for cell in row)
    ]

    misplaced_answer = (
        f"{misplaced['colour'].capitalize()} product labelled "
        f"{misplaced['category']} on {SHELF_NAMES[misplaced['row']]}"
    )

    tasks = []
    for colour in ["red", "blue", "green"]:
        tasks.append({
            "id": f"count_{colour}",
            "question": f"How many {colour} products are visible on the shelves?",
            "answer": str(counts[colour]),
            "type": "counting",
        })

    tasks.append({
        "id": "empty_row",
        "question": "Which shelf row is completely empty? If none is completely empty, answer 'None'.",
        "answer": ", ".join(empty_rows) if empty_rows else "None",
        "type": "spatial",
    })

    tasks.append({
        "id": "misplaced_product",
        "question": (
            "Each shelf has a category label. Find the one product whose printed "
            "category does not match its shelf's category. State the product colour "
            "and its current shelf row."
        ),
        "answer": misplaced_answer,
        "type": "anomaly",
    })

    # Render the image from the same structured scene data used for answers.
    W, H = 1000, 620
    img = Image.new("RGB", (W, H), (246, 247, 249))
    d = ImageDraw.Draw(img)
    d.text((35, 20), f"RETAIL SHELF SAMPLE {sample_id:04d}",
           fill=(30, 40, 55), font=_font(27))

    left, right = 65, 935
    top, shelf_h = 105, 145
    slot_w = (right - left - 20) // cols

    for r in range(rows):
        y0 = top + r * shelf_h
        d.rounded_rectangle((left, y0, right, y0 + 12), radius=4,
                            fill=(105, 115, 125))
        d.text((left, y0 + 20), f"{SHELF_NAMES[r]} — {ROW_CATEGORIES[r]}",
               fill=(70, 78, 88), font=_font(16))

        for c in range(cols):
            x = left + 10 + c * slot_w
            colour = scene[r][c]
            if colour is not None:
                category = product_categories[r][c]
                rgb = PALETTE[colour]
                d.rounded_rectangle(
                    (x + 12, y0 + 48, x + slot_w - 12, y0 + 125),
                    radius=8, fill=rgb, outline=(45, 50, 60), width=2,
                )
                d.rectangle((x + 17, y0 + 78, x + slot_w - 17, y0 + 94),
                            fill=(250, 250, 250))
                # The printed category is the visual evidence for the anomaly task.
                d.text((x + 19, y0 + 98), category or "",
                       fill=(35, 35, 35), font=_font(11))

    d.text((65, 570), "Synthetic illustration • not a photograph",
           fill=(100, 105, 115), font=_font(15))

    image_name = f"sample_{sample_id:04d}.png"
    img.save(out_dir / image_name)

    return {
        "id": f"sample_{sample_id:04d}",
        "image": image_name,
        "scene": scene,
        "product_categories": product_categories,
        "tasks": tasks,
        "answer_source": (
            "Computed from the structured scene grid and product-category metadata "
            "before model evaluation. Shelf and product category labels are rendered "
            "visibly in the image."
        ),
    }


def generate_dataset(n: int, out_dir: str | Path, seed: int = 42):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = [make_sample(i + 1, out_dir, seed + i) for i in range(n)]
    (out_dir / "dataset.json").write_text(
        json.dumps(records, indent=2), encoding="utf-8"
    )
    return records
