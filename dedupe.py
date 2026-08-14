"""
dedupe.py — find and separate duplicate images/videos using perceptual hashing.

Interactive: choose images/videos/both, enter source folder, enter output
folder (no more hardcoded 'output/'). Originals are never modified — unique
files are copied out, duplicates and corrupt files are just reported.
"""

import sys

import cv2
from PIL import Image
import imagehash

from utils import IMAGE_EXTS, VIDEO_EXTS, ensure_dir, prompt_choice, prompt_path, setup_logging
import os
import shutil

log = setup_logging("dedupe")


def hash_image(image_path):
    with Image.open(image_path) as image:
        return imagehash.average_hash(image)


def hash_video(video_path):
    """Extract the middle frame of a video and perceptual-hash it."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise IOError(f"Cannot open video: {video_path}")

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count <= 0:
        cap.release()
        raise IOError(f"No frames found in: {video_path}")

    middle_frame_idx = frame_count // 2
    cap.set(cv2.CAP_PROP_POS_FRAMES, middle_frame_idx)
    success, frame = cap.read()
    cap.release()

    if not success or frame is None:
        raise IOError(f"Could not read frame from: {video_path}")

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(frame_rgb)
    return imagehash.average_hash(pil_image)


def find_duplicates(root_folder, extensions, hash_func):
    """
    Recursively classify files under root_folder as kept, duplicate, or corrupt.

    When two files share a hash, the larger one (by file size) is kept and
    the smaller one is treated as the duplicate — this avoids accidentally
    keeping a lower-quality/compressed copy over the original.
    """
    file_hashes = {}  # hash_value -> currently-kept file_path
    duplicates = []
    corrupt = []

    for dirpath, _, filenames in os.walk(root_folder):
        for filename in filenames:
            if filename.lower().endswith(tuple(extensions)):
                file_path = os.path.join(dirpath, filename)
                try:
                    hash_value = hash_func(file_path)
                except (IOError, SyntaxError, OSError) as e:
                    log.warning(f"[corrupt/unreadable] {file_path}: {e}")
                    corrupt.append(file_path)
                    continue

                if hash_value in file_hashes:
                    existing_path = file_hashes[hash_value]
                    try:
                        existing_size = os.path.getsize(existing_path)
                        new_size = os.path.getsize(file_path)
                    except OSError as e:
                        log.warning(f"Could not compare sizes for {file_path}: {e}")
                        duplicates.append(file_path)
                        continue

                    if new_size > existing_size:
                        # The new file is bigger/better quality — swap it in
                        # and demote the previously-kept (smaller) file.
                        log.info(
                            f"Keeping larger file: {file_path} ({new_size} bytes) "
                            f"over {existing_path} ({existing_size} bytes)"
                        )
                        file_hashes[hash_value] = file_path
                        duplicates.append(existing_path)
                    else:
                        duplicates.append(file_path)
                else:
                    file_hashes[hash_value] = file_path

    kept = list(file_hashes.values())
    return kept, duplicates, corrupt


def process(base_path, output_base, extensions, hash_func, label):
    base_path = str(base_path) + os.sep
    kept, duplicates, corrupt = find_duplicates(base_path, extensions, hash_func)

    for src_path in kept:
        rel_path = os.path.relpath(src_path, base_path)
        dst_path = os.path.join(output_base, rel_path)
        os.makedirs(os.path.dirname(dst_path) or ".", exist_ok=True)
        try:
            shutil.copy2(src_path, dst_path)
        except Exception as e:
            log.error(f"Failed to copy {src_path}: {e}")

    log.info(
        f"{label} done. Kept {len(kept)}, skipped {len(duplicates)} duplicate(s), "
        f"{len(corrupt)} corrupt file(s). Saved to '{output_base}'. Input folder left unchanged."
    )
    if duplicates:
        log.info("Duplicates found (not copied):")
        for d in duplicates:
            print(f"  - {d}")
    if corrupt:
        log.info("Corrupt/unreadable files (skipped):")
        for c in corrupt:
            print(f"  - {c}")


def main():
    print("=== Duplicate Remover (Images/Videos) ===")
    choice = prompt_choice(
        "What would you like to de-duplicate?",
        {"1": "Images", "2": "Videos", "3": "Both"},
    )

    source = prompt_path("Enter the directory path to scan")
    output = prompt_path(
        "Enter the output directory for unique files (will be created if missing)",
        must_exist=False,
    )
    ensure_dir(output)

    if choice in ("1", "3"):
        process(source, str(output), IMAGE_EXTS, hash_image, "Image de-duplication")
    if choice in ("2", "3"):
        process(source, str(output), VIDEO_EXTS, hash_video, "Video de-duplication")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nCancelled.")
