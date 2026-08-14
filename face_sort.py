"""
face_sort.py — persistent, face-similarity-based photo sorter with dedupe.

The workflow:
  1. Pre-sort dedupe on the source folder (skip exact/near-duplicate images
     entirely, before spending GPU time detecting faces in them).
  2. Detect faces + compute embeddings for every remaining image.
  3. Match each face against PERSISTENT identities stored in a SQLite DB
     (not just faces seen in this run) — a match reuses that person's
     existing folder; no match creates a new person_N folder.
  4. Copy the image into every matched person's folder (a group photo with
     3 people goes into all 3 folders). Skips the copy if that exact image
     (by hash) was already filed under that person in a previous run.
  5. Post-sort dedupe inside each person_N/ folder, in case two
     differently-named copies of the same photo ended up there.

Matching modes (--match_mode):
  centroid  (default) — compare a new face against one running-average
             embedding per known person. Fast, scales with number of
             people, not number of photos.
  per_face  — compare against every individual stored face embedding for a
             person (capped by --per_face_cap for performance) and take the
             best match. More precise on people with widely varying photos
             (angles/lighting/glasses), slower as the library grows.

Depends on face_cluster.py (face detection engine, hashing, image
extensions) and dedupe.py (perceptual-hash duplicate detection) — both are
imported directly rather than duplicating that logic here.

Usage:
    python face_sort.py --source_dir /path/to/photos --people_dir ./sorted_people
"""

import argparse
import json
import os
import shutil
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import dedupe as dedupe_mod
import face_cluster
from utils import ensure_dir, prompt_choice, prompt_path, prompt_yes_no, setup_logging

log = setup_logging("face_sort")


def _lazy_imports():
    """Reuse face_cluster's lazy-loaded cv2/numpy/PIL instead of importing them again."""
    global cv2, np, Image
    face_cluster._lazy_imports()
    cv2 = face_cluster.cv2
    np = face_cluster.np
    Image = face_cluster.Image


# -----------------------
# DB
# -----------------------
SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS images (
    id INTEGER PRIMARY KEY,
    path TEXT,
    sha1 TEXT UNIQUE,
    width INTEGER,
    height INTEGER
);

CREATE TABLE IF NOT EXISTS people (
    id INTEGER PRIMARY KEY,
    folder_name TEXT UNIQUE,
    centroid_json TEXT,
    face_count INTEGER DEFAULT 0,
    weight_sum REAL DEFAULT 0,
    created_at TEXT
);

CREATE TABLE IF NOT EXISTS faces (
    id INTEGER PRIMARY KEY,
    image_id INTEGER,
    person_id INTEGER,
    bbox TEXT,
    score REAL,
    embedding_json TEXT,
    FOREIGN KEY(image_id) REFERENCES images(id),
    FOREIGN KEY(person_id) REFERENCES people(id)
);

CREATE TABLE IF NOT EXISTS person_images (
    person_id INTEGER,
    image_id INTEGER,
    sha1 TEXT,
    PRIMARY KEY (person_id, image_id),
    FOREIGN KEY(person_id) REFERENCES people(id),
    FOREIGN KEY(image_id) REFERENCES images(id)
);
"""


def init_db(db_path: Path):
    conn = sqlite3.connect(str(db_path))
    conn.executescript(SCHEMA_SQL)
    # Migration for DBs created before weight_sum existed — safe no-op if already present.
    try:
        conn.execute("ALTER TABLE people ADD COLUMN weight_sum REAL DEFAULT 0")
        # Backfill: approximate legacy (unweighted) faces as weight 1.0 each, so the
        # next weighted update blends in rather than discarding the existing centroid.
        conn.execute(
            "UPDATE people SET weight_sum = face_count WHERE weight_sum = 0 AND face_count > 0"
        )
        conn.commit()
    except sqlite3.OperationalError:
        pass
    conn.commit()
    return conn


def load_people_cache(conn, match_mode, per_face_cap):
    """
    Load every known person and their centroid embedding. In per_face mode,
    also load up to `per_face_cap` of their most recent individual face
    embeddings, so matching can compare against all of them, not just the
    average.
    """
    cur = conn.cursor()
    cur.execute(
        "SELECT id, folder_name, centroid_json, face_count, weight_sum FROM people"
    )
    people = {}
    for pid, folder_name, centroid_json, face_count, weight_sum in cur.fetchall():
        centroid = (
            np.array(json.loads(centroid_json), dtype=np.float32)
            if centroid_json
            else None
        )
        people[pid] = {
            "folder_name": folder_name,
            "centroid": centroid,
            "face_count": face_count,
            "weight_sum": weight_sum or 0.0,
            "embeddings": [],
        }

    if match_mode == "per_face":
        cur.execute("SELECT person_id, embedding_json FROM faces ORDER BY id DESC")
        counts = {}
        for pid, emb_json in cur.fetchall():
            if pid not in people:
                continue
            counts.setdefault(pid, 0)
            if counts[pid] >= per_face_cap:
                continue
            people[pid]["embeddings"].append(
                np.array(json.loads(emb_json), dtype=np.float32)
            )
            counts[pid] += 1

    return people


def cosine_sim(a, b):
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-10
    return float(np.dot(a, b) / denom)


def match_person(embedding, people, match_mode, sim_thresh, margin=0.08):
    """
    Return (person_id, similarity) for a confident match, or (None, best_sim_seen).
    Requires the top match to clear sim_thresh AND beat the second-best candidate
    by at least `margin` — an ambiguous near-tie between two people is treated as
    unmatched rather than guessed, which is what creates a brand-new person folder
    instead of silently misfiling into the wrong one.
    """
    best_pid, best_sim = None, -1.0
    second_sim = -1.0
    for pid, info in people.items():
        if match_mode == "per_face" and info["embeddings"]:
            sim = max(cosine_sim(embedding, e) for e in info["embeddings"])
        elif info["centroid"] is not None:
            sim = cosine_sim(embedding, info["centroid"])
        else:
            continue
        if sim > best_sim:
            second_sim = best_sim
            best_sim, best_pid = sim, pid
        elif sim > second_sim:
            second_sim = sim

    if best_pid is None or best_sim < sim_thresh:
        return None, best_sim
    if second_sim >= 0 and (best_sim - second_sim) < margin:
        return None, best_sim
    return best_pid, best_sim


def create_person(conn, people_dir, people_cache):
    cur = conn.cursor()
    n = 0
    existing_names = {info["folder_name"] for info in people_cache.values()}
    while f"person_{n}" in existing_names:
        n += 1
    folder_name = f"person_{n}"
    cur.execute(
        "INSERT INTO people (folder_name, centroid_json, face_count, weight_sum, created_at) VALUES (?, NULL, 0, 0, ?)",
        (folder_name, datetime.now(timezone.utc).isoformat()),
    )
    conn.commit()
    pid = cur.lastrowid
    ensure_dir(people_dir / folder_name)
    people_cache[pid] = {
        "folder_name": folder_name,
        "centroid": None,
        "face_count": 0,
        "weight_sum": 0.0,
        "embeddings": [],
    }
    return pid


def update_person_with_face(conn, people_cache, pid, embedding, score=1.0):
    """
    Incrementally update the running centroid, weighted by detection confidence
    (`score`) rather than a plain unweighted average — a strong, clear detection
    shifts the centroid more than a marginal, low-confidence one.
    """
    info = people_cache[pid]
    old_weight = info["weight_sum"]
    if info["centroid"] is None:
        new_centroid = embedding.copy()
    else:
        new_centroid = (info["centroid"] * old_weight + embedding * score) / (
            old_weight + score
        )
    new_weight = old_weight + score
    new_count = info["face_count"] + 1

    conn.execute(
        "UPDATE people SET centroid_json = ?, face_count = ?, weight_sum = ? WHERE id = ?",
        (json.dumps(new_centroid.tolist()), new_count, new_weight, pid),
    )
    conn.commit()

    info["centroid"] = new_centroid
    info["face_count"] = new_count
    info["weight_sum"] = new_weight
    info["embeddings"].append(embedding)


def already_sorted(conn, pid, sha1):
    cur = conn.cursor()
    cur.execute(
        """SELECT 1 FROM person_images pi
           JOIN images i ON pi.image_id = i.id
           WHERE pi.person_id = ? AND i.sha1 = ?""",
        (pid, sha1),
    )
    return cur.fetchone() is not None


def record_image(conn, path, sha1, width, height):
    conn.execute(
        "INSERT OR IGNORE INTO images (path, sha1, width, height) VALUES (?, ?, ?, ?)",
        (str(path), sha1, width, height),
    )
    conn.commit()
    cur = conn.cursor()
    cur.execute("SELECT id FROM images WHERE sha1 = ?", (sha1,))
    return cur.fetchone()[0]


def record_face(conn, image_id, person_id, bbox, score, embedding):
    conn.execute(
        "INSERT INTO faces (image_id, person_id, bbox, score, embedding_json) VALUES (?, ?, ?, ?, ?)",
        (
            image_id,
            person_id,
            json.dumps([float(x) for x in bbox]),
            float(score),
            json.dumps(embedding.tolist()),
        ),
    )
    conn.commit()


def record_person_image(conn, person_id, image_id, sha1):
    conn.execute(
        "INSERT OR IGNORE INTO person_images (person_id, image_id, sha1) VALUES (?, ?, ?)",
        (person_id, image_id, sha1),
    )
    conn.commit()


def copy_into_person_folder(
    src_path: Path, people_dir: Path, folder_name: str, sha1: str
):
    dest_dir = ensure_dir(people_dir / folder_name)
    dest_path = dest_dir / src_path.name
    if dest_path.exists():
        if dest_path.stat().st_size == src_path.stat().st_size:
            return dest_path  # treat as already-present, don't duplicate
        dest_path = dest_dir / f"{src_path.stem}_{sha1[:8]}{src_path.suffix}"
    shutil.copy2(src_path, dest_path)
    return dest_path


# -----------------------
# Dedupe steps (reusing dedupe.py)
# -----------------------
def predupe_source(source_dir: Path):
    log.info(
        "Pre-sort dedupe: scanning source folder for duplicates before face detection..."
    )
    kept, duplicates, corrupt = dedupe_mod.find_duplicates(
        str(source_dir) + os.sep, tuple(face_cluster.IMAGE_EXTS), dedupe_mod.hash_image
    )
    log.info(
        f"Pre-sort dedupe: {len(kept)} unique image(s) will be processed, "
        f"{len(duplicates)} duplicate(s) skipped (won't waste GPU time), "
        f"{len(corrupt)} corrupt file(s) skipped."
    )
    return [Path(p) for p in kept]


def postdedupe_person_folders(people_dir: Path, people_cache: dict):
    log.info("Post-sort dedupe: checking each person folder for duplicate copies...")
    removed_total = 0
    for info in people_cache.values():
        folder = people_dir / info["folder_name"]
        if not folder.is_dir():
            continue
        _, duplicates, _ = dedupe_mod.find_duplicates(
            str(folder) + os.sep, tuple(face_cluster.IMAGE_EXTS), dedupe_mod.hash_image
        )
        for dup_path in duplicates:
            try:
                os.remove(dup_path)
                removed_total += 1
                log.info(f"Removed duplicate in {info['folder_name']}: {dup_path}")
            except OSError as e:
                log.warning(f"Could not remove duplicate {dup_path}: {e}")
    log.info(f"Post-sort dedupe done. {removed_total} duplicate file(s) removed.")


# -----------------------
# Main pipeline
# -----------------------
def run_pipeline(
    source_dir,
    people_dir,
    db_name="people.db",
    match_mode="centroid",
    sim_thresh=0.45,
    margin=0.08,
    per_face_cap=50,
    device=None,
    det_thresh=0.5,
    min_face_size=40,
    do_predupe=True,
    do_postdedupe=True,
):
    _lazy_imports()

    source_dir = Path(source_dir)
    people_dir = ensure_dir(Path(people_dir))
    db_path = people_dir / db_name
    conn = init_db(db_path)

    if do_predupe:
        image_paths = predupe_source(source_dir)
    else:
        image_paths = sorted(
            p
            for p in source_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in face_cluster.IMAGE_EXTS
        )

    log.info(f"{len(image_paths)} image(s) to process")

    engine = face_cluster.FaceEngine(
        device=device, det_thresh=det_thresh, min_face_size=min_face_size
    )
    people_cache = load_people_cache(conn, match_mode, per_face_cap)

    new_people_count = 0
    matched_faces_count = 0
    images_with_no_face = 0

    for img_path in image_paths:
        try:
            sha1 = face_cluster.sha1_of_file(img_path)
            with Image.open(img_path) as im:
                width, height = im.size
            image_id = record_image(conn, img_path, sha1, width, height)

            bgr = cv2.imdecode(
                np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR
            )
            if bgr is None:
                bgr = cv2.cvtColor(
                    np.array(Image.open(img_path).convert("RGB")), cv2.COLOR_RGB2BGR
                )

            results = engine.detect(bgr)
            if not results:
                images_with_no_face += 1
                continue

            matched_person_ids = set()

            for r in results:
                bbox, score, emb = r["bbox"], r["score"], r["embedding"]
                if emb is None:
                    continue

                pid, sim = match_person(
                    emb, people_cache, match_mode, sim_thresh, margin
                )
                if pid is None:
                    pid = create_person(conn, people_dir, people_cache)
                    new_people_count += 1
                    log.info(
                        f"New person: {people_cache[pid]['folder_name']} (best existing sim was {sim:.3f})"
                    )
                else:
                    matched_faces_count += 1

                update_person_with_face(conn, people_cache, pid, emb, score=score)
                record_face(conn, image_id, pid, bbox, score, emb)
                matched_person_ids.add(pid)

            # Copy this image into every distinct matched person's folder,
            # skipping any person it's already been filed under before.
            for pid in matched_person_ids:
                if already_sorted(conn, pid, sha1):
                    continue
                folder_name = people_cache[pid]["folder_name"]
                copy_into_person_folder(img_path, people_dir, folder_name, sha1)
                record_person_image(conn, pid, image_id, sha1)

        except Exception as e:
            log.error(f"Error processing {img_path}: {e}")

    log.info(
        f"Sorting done. {new_people_count} new person folder(s) created, "
        f"{matched_faces_count} face(s) matched to existing people, "
        f"{images_with_no_face} image(s) had no detectable face."
    )

    if do_postdedupe:
        postdedupe_person_folders(people_dir, people_cache)

    conn.close()
    log.info(f"Done. DB at: {db_path}, sorted photos under: {people_dir}")


# -----------------------
# Interactive + CLI entry points
# -----------------------
def run_interactive():
    print("=== Face-Based Photo Sorter (persistent identities, GPU-accelerated) ===")
    source_dir = prompt_path("Enter the folder path containing photos to sort")
    people_dir = prompt_path(
        "Enter the folder where sorted person_N folders + database should live (created if missing)",
        must_exist=False,
    )
    mode_choice = prompt_choice(
        "Matching mode:",
        {
            "1": "Centroid (fast, default)",
            "2": "Per-face (slower, compares against every known face)",
        },
    )
    match_mode = "centroid" if mode_choice == "1" else "per_face"

    thresh_raw = input(
        "Similarity threshold 0-1 (default 0.45, higher = stricter): "
    ).strip()
    sim_thresh = float(thresh_raw) if thresh_raw else 0.45

    margin_raw = input(
        "Match margin 0-1 (default 0.08) — how much clearer the best match must be "
        "than the second-best before it's trusted, to avoid ambiguous mismatches: "
    ).strip()
    margin = float(margin_raw) if margin_raw else 0.08

    do_predupe = prompt_yes_no(
        "Run dedupe on source folder before sorting?", default=True
    )
    do_postdedupe = prompt_yes_no(
        "Run dedupe within each person folder after sorting?", default=True
    )

    run_pipeline(
        source_dir,
        people_dir,
        match_mode=match_mode,
        sim_thresh=sim_thresh,
        margin=margin,
        do_predupe=do_predupe,
        do_postdedupe=do_postdedupe,
    )


def main():
    if len(sys.argv) > 1:
        parser = argparse.ArgumentParser(
            description="Persistent face-based photo sorter with dedupe"
        )
        parser.add_argument(
            "--source_dir", required=True, help="folder of photos to sort"
        )
        parser.add_argument(
            "--people_dir",
            default="./sorted_people",
            help="output folder for person_N/ + DB",
        )
        parser.add_argument("--db_name", default="people.db")
        parser.add_argument(
            "--match_mode", choices=["centroid", "per_face"], default="centroid"
        )
        parser.add_argument("--sim_thresh", type=float, default=0.45)
        parser.add_argument(
            "--margin",
            type=float,
            default=0.08,
            help="required gap between best and second-best match to accept it",
        )
        parser.add_argument(
            "--per_face_cap",
            type=int,
            default=50,
            help="max stored faces compared per person in per_face mode",
        )
        parser.add_argument(
            "--device", default=None, help="'cuda' or 'cpu' (auto-detected if omitted)"
        )
        parser.add_argument(
            "--det_thresh",
            type=float,
            default=0.5,
            help="InsightFace detection confidence cutoff",
        )
        parser.add_argument(
            "--min_face_size",
            type=int,
            default=40,
            help="drop detected faces smaller than this many pixels",
        )
        parser.add_argument(
            "--no_predupe", action="store_true", help="skip dedupe before sorting"
        )
        parser.add_argument(
            "--no_postdedupe", action="store_true", help="skip dedupe after sorting"
        )
        args = parser.parse_args()

        source_dir = Path(args.source_dir)
        if not source_dir.exists():
            log.error(f"source_dir not found: {source_dir}")
            sys.exit(1)

        run_pipeline(
            source_dir,
            Path(args.people_dir),
            db_name=args.db_name,
            match_mode=args.match_mode,
            sim_thresh=args.sim_thresh,
            margin=args.margin,
            per_face_cap=args.per_face_cap,
            device=args.device,
            det_thresh=args.det_thresh,
            min_face_size=args.min_face_size,
            do_predupe=not args.no_predupe,
            do_postdedupe=not args.no_postdedupe,
        )
    else:
        run_interactive()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nCancelled.")
