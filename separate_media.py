"""
separate_media.py — sort a folder's files into Images/ Videos/ (Others/) subfolders.

Works both ways:
  - Interactively (just run it, it'll prompt you): python separate_media.py
  - With CLI flags for scripting/automation, same as before:
        python separate_media.py "/path/to/folder" --copy --recursive --others
"""

import argparse
import shutil
import sys
from pathlib import Path

from utils import IMAGE_EXTS, VIDEO_EXTS, prompt_path, prompt_yes_no, setup_logging

log = setup_logging("separate_media")


def separate_media(source_folder, recursive=False, copy_files=False, move_others=False):
    source = Path(source_folder).expanduser().resolve()

    if not source.is_dir():
        log.error(f"'{source}' is not a valid directory.")
        return

    images_dir = source / "Images"
    videos_dir = source / "Videos"
    others_dir = source / "Others"

    images_dir.mkdir(exist_ok=True)
    videos_dir.mkdir(exist_ok=True)
    if move_others:
        others_dir.mkdir(exist_ok=True)

    skip_dirs = {images_dir, videos_dir, others_dir}
    pattern = "**/*" if recursive else "*"
    counts = {"images": 0, "videos": 0, "others": 0, "skipped": 0}

    for file_path in source.glob(pattern):
        if not file_path.is_file():
            continue
        if any(parent in skip_dirs for parent in file_path.parents):
            continue

        ext = file_path.suffix.lower()

        if ext in IMAGE_EXTS:
            target_dir, key = images_dir, "images"
        elif ext in VIDEO_EXTS:
            target_dir, key = videos_dir, "videos"
        elif move_others:
            target_dir, key = others_dir, "others"
        else:
            counts["skipped"] += 1
            continue

        destination = target_dir / file_path.name
        if destination.exists():
            stem, suffix = file_path.stem, file_path.suffix
            i = 1
            while destination.exists():
                destination = target_dir / f"{stem}_{i}{suffix}"
                i += 1

        try:
            if copy_files:
                shutil.copy2(file_path, destination)
            else:
                shutil.move(str(file_path), str(destination))
            counts[key] += 1
        except Exception as e:
            log.error(f"Failed to process {file_path}: {e}")

    log.info(
        f"Done. Images: {counts['images']}, Videos: {counts['videos']}, "
        f"Others: {counts['others']}, Skipped (left in place): {counts['skipped']}"
    )


def run_interactive():
    print("=== Separate Media by Type ===")
    folder = prompt_path("Enter the folder path to organize")
    recursive = prompt_yes_no("Include subfolders too?", default=False)
    copy_files = prompt_yes_no("Copy files instead of moving them?", default=False)
    move_others = prompt_yes_no("Also move unrecognized file types into 'Others'?", default=False)
    separate_media(folder, recursive=recursive, copy_files=copy_files, move_others=move_others)


def main():
    if len(sys.argv) > 1:
        parser = argparse.ArgumentParser(
            description="Separate images and videos in a folder into subfolders."
        )
        parser.add_argument("folder", help="Path to the folder to organize")
        parser.add_argument("--copy", action="store_true", help="Copy files instead of moving them")
        parser.add_argument("--recursive", action="store_true", help="Include files in subfolders too")
        parser.add_argument("--others", action="store_true", help="Also move unrecognized file types")
        args = parser.parse_args()
        separate_media(args.folder, recursive=args.recursive, copy_files=args.copy, move_others=args.others)
    else:
        run_interactive()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nCancelled.")
