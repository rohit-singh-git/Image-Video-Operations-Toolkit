"""
main.py — single entry point for the Image/Video Operations toolkit.

Run this and pick what you want to do; it delegates to the relevant module.
Each module can still be run standalone (python effects.py, python dedupe.py, etc.)
"""

import sys

from utils import prompt_choice, setup_logging

log = setup_logging("main")


def main():
    print("=== Image/Video Operations Toolkit ===\n")
    choice = prompt_choice(
        "What do you want to do?",
        {
            "1": "Separate media by type (Images/Videos/Others)",
            "2": "Remove duplicates (images/videos)",
            "3": "Bulk rename files",
            "4": "Apply image effects (grayscale/cartoonize)",
            "5": "Sort into existing named Gallery (images+videos, persistent)",
            "6": "Sort photos into new auto-numbered folders (persistent, GPU, with dedupe)",
            "7": "Face detection & clustering — legacy one-shot (GPU)",
            "8": "Exit",
        },
    )

    if choice == "1":
        import separate_media

        separate_media.run_interactive()
    elif choice == "2":
        import dedupe

        dedupe.main()
    elif choice == "3":
        import rename

        rename.main()
    elif choice == "4":
        import effects

        effects.main()
    elif choice == "5":
        import gallery_sort

        try:
            gallery_sort.run_interactive()
        except ImportError as e:
            log.error(
                f"Gallery sorting dependencies aren't installed ({e}). "
                "See README.md for the optional install steps (uv sync --extra faces)."
            )
    elif choice == "6":
        import face_sort

        try:
            face_sort.run_interactive()
        except ImportError as e:
            log.error(
                f"Face sorting dependencies aren't installed ({e}). "
                "See README.md for the optional install steps (uv sync --extra faces)."
            )
    elif choice == "7":
        import face_cluster

        try:
            face_cluster.run_interactive()
        except ImportError as e:
            log.error(
                f"Face clustering dependencies aren't installed ({e}). "
                "See README.md for the optional install steps (uv sync --extra faces)."
            )
    elif choice == "8":
        print("Goodbye.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nCancelled.")
