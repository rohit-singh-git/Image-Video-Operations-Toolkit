"""
utils.py — shared helpers used across all image/video operation scripts.

Keeping this separate avoids duplicating path-validation, extension lists,
and logging setup in every script.
"""

import logging
import os
from pathlib import Path

IMAGE_EXTS = {
    ".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tiff", ".tif",
    ".webp", ".heic", ".heif", ".raw", ".cr2", ".nef", ".svg", ".ico",
}

VIDEO_EXTS = {
    ".mp4", ".mov", ".avi", ".mkv", ".wmv", ".flv", ".webm",
    ".m4v", ".mpg", ".mpeg", ".3gp", ".ts", ".vob",
}


def setup_logging(name: str) -> logging.Logger:
    """Consistent logging setup for every script (console output with level tags)."""
    logger = logging.getLogger(name)
    if not logger.handlers:  # avoid duplicate handlers if called twice
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def prompt_path(message: str, must_exist: bool = True, must_be_dir: bool = True) -> Path:
    """
    Repeatedly prompt the user for a filesystem path until a valid one is given.
    No more hardcoded paths anywhere — this is the single place paths are entered.
    """
    while True:
        raw = input(f"{message}: ").strip().strip('"').strip("'")
        if not raw:
            print("Path cannot be empty. Try again.")
            continue

        path = Path(raw).expanduser().resolve()

        if must_exist and not path.exists():
            print(f"'{path}' does not exist. Try again.")
            continue
        if must_exist and must_be_dir and not path.is_dir():
            print(f"'{path}' is not a directory. Try again.")
            continue

        return path


def prompt_choice(message: str, options: dict) -> str:
    """
    Show a numbered menu built from `options` ({key: label}) and return the
    selected key. Loops until a valid choice is made.
    """
    print(message)
    for key, label in options.items():
        print(f"  {key}. {label}")
    while True:
        choice = input(f"Enter choice ({'/'.join(options.keys())}): ").strip()
        if choice in options:
            return choice
        print("Invalid choice. Try again.")


def prompt_yes_no(message: str, default: bool = False) -> bool:
    suffix = " [Y/n]: " if default else " [y/N]: "
    while True:
        raw = input(message + suffix).strip().lower()
        if not raw:
            return default
        if raw in ("y", "yes"):
            return True
        if raw in ("n", "no"):
            return False
        print("Please answer y or n.")


def iter_files(root: Path, recursive: bool, extensions: set):
    """Yield files under `root` matching `extensions` (lowercased suffix match)."""
    pattern = "**/*" if recursive else "*"
    for p in root.glob(pattern):
        if p.is_file() and p.suffix.lower() in extensions:
            yield p


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path
