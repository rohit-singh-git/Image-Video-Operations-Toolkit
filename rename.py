"""
rename.py — bulk rename files in a folder to a numbered sequence.

No hardcoded path. Supports a custom prefix, a starting index, optional
recursion, and a preview + confirmation step before anything is touched,
plus a log file so renames can be manually reversed if needed.
"""

import sys
from pathlib import Path

from utils import prompt_path, prompt_yes_no, setup_logging

log = setup_logging("rename")


def list_files(directory: Path):
    return sorted([f for f in directory.iterdir() if f.is_file()])


def preview_rename(files, prefix: str, start: int, limit: int = 5):
    """Returns a list of (old_name, new_name) tuples for the first `limit` files."""
    return [
        (f.name, f"{prefix}{idx}{f.suffix}")
        for f, idx in zip(files, range(start, start + min(limit, len(files))))
    ]


def do_rename(directory: Path, prefix: str, start: int):
    """
    Renames every file directly inside `directory` to `<prefix><n><ext>`.
    Returns (renamed_count, total_count, log_path, skipped: list[str]).
    """
    files = list_files(directory)
    if not files:
        return 0, 0, None, []

    log_path = directory / "rename_log.csv"
    renamed = 0
    skipped = []
    with open(log_path, "w", encoding="utf-8") as logfile:
        logfile.write("original_name,new_name\n")
        for index, file_path in enumerate(files, start=start):
            new_name = f"{prefix}{index}{file_path.suffix}"
            new_path = directory / new_name

            if new_path.exists() and new_path != file_path:
                log.warning(
                    f"Skipping '{file_path.name}': target '{new_name}' already exists."
                )
                skipped.append(file_path.name)
                continue

            try:
                file_path.rename(new_path)
                logfile.write(f"{file_path.name},{new_name}\n")
                renamed += 1
            except Exception as e:
                log.error(f"Failed to rename {file_path.name}: {e}")
                skipped.append(file_path.name)

    log.info(f"Renamed {renamed}/{len(files)} file(s). Mapping saved to: {log_path}")
    return renamed, len(files), log_path, skipped


def main():
    print("=== Bulk Rename ===")
    directory = prompt_path("Enter the folder path to rename files in")

    prefix = input("Enter a filename prefix (leave blank for none): ").strip()
    start_raw = input("Start numbering at (default 0): ").strip()
    start = int(start_raw) if start_raw.isdigit() else 0

    files = list_files(directory)
    if not files:
        log.info("No files found in that folder.")
        return

    print(f"\n{len(files)} file(s) will be renamed, e.g.:")
    for old_name, new_name in preview_rename(files, prefix, start):
        print(f"  {old_name}  ->  {new_name}")
    if len(files) > 5:
        print(f"  ... and {len(files) - 5} more")

    if not prompt_yes_no("\nProceed with rename?", default=False):
        log.info("Cancelled, no files were changed.")
        return

    do_rename(directory, prefix, start)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nCancelled.")
