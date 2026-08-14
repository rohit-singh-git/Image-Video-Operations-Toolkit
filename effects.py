"""
effects.py — apply per-image visual filters: grayscale and/or cartoonize.

Merged from the old grayscale.py + temp.py, since both are "run an OpenCV
filter over every image in a folder" operations. Fully interactive:
no hardcoded folders, choice of recursive scan, and choice of in-place
edit vs. writing to a separate output folder (so you never destroy your
originals by accident).
"""

import sys

import cv2

from utils import IMAGE_EXTS, ensure_dir, iter_files, prompt_choice, prompt_path, prompt_yes_no, setup_logging

log = setup_logging("effects")


def to_grayscale(img):
    if len(img.shape) == 2:  # already single-channel
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def to_cartoon(img):
    """Cartoonize a BGR image: edge mask + bilateral-smoothed color, combined."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray_blur = cv2.medianBlur(gray, 5)
    edges = cv2.adaptiveThreshold(
        gray_blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 9
    )
    color = cv2.bilateralFilter(img, 9, 300, 300)
    return cv2.bitwise_and(color, color, mask=edges)


def process_folder(root, recursive, effect_func, in_place, output_root, effect_name):
    processed = failed = 0

    for file_path in iter_files(root, recursive, IMAGE_EXTS):
        try:
            img = cv2.imread(str(file_path))
            if img is None:
                log.warning(f"Could not read (skipped, left untouched): {file_path}")
                failed += 1
                continue

            result = effect_func(img)

            if in_place:
                dest = file_path
            else:
                rel = file_path.relative_to(root)
                dest = output_root / rel
                ensure_dir(dest.parent)

            ok = cv2.imwrite(str(dest), result)
            if not ok:
                log.warning(f"Failed to write: {dest}")
                failed += 1
                continue

            processed += 1
        except Exception as e:
            log.error(f"Error processing {file_path}: {e}")
            failed += 1

    log.info(f"{effect_name}: processed {processed}, failed {failed}.")


def main():
    print("=== Image Effects ===")
    effect_choice = prompt_choice(
        "Which effect do you want to apply?",
        {"1": "Grayscale", "2": "Cartoonize", "3": "Both"},
    )

    root = prompt_path("Enter the folder path containing images")
    recursive = prompt_yes_no("Include subfolders too?", default=False)
    in_place = prompt_yes_no(
        "Overwrite images in place? (No = write copies to an output folder, originals kept)",
        default=False,
    )

    output_root = None
    if not in_place:
        output_root = root.parent / f"{root.name}_output"
        ensure_dir(output_root)
        log.info(f"Output will be written to: {output_root}")

    if effect_choice in ("1", "3"):
        process_folder(root, recursive, to_grayscale, in_place,
                        output_root if not in_place else None, "Grayscale")
    if effect_choice in ("2", "3"):
        # If both effects and not in-place, cartoon output goes in its own subfolder
        cartoon_output = output_root
        if effect_choice == "3" and output_root is not None:
            cartoon_output = output_root.parent / f"{output_root.name}_cartoon"
            ensure_dir(cartoon_output)
        process_folder(root, recursive, to_cartoon, in_place,
                        cartoon_output if not in_place else None, "Cartoonize")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nCancelled.")
