"""
gallery_sort.py — sort incoming photos/videos into an EXISTING named Gallery
structure (Gallery/<Name>/images/, Gallery/<Name>/videos/), matching against
people already indexed from that Gallery. Unmatched files go to Gallery/Unsorted/.

Two separate modes, run independently:

  index  — (re)builds the face database FROM SCRATCH by scanning every
           Gallery/<Name>/images/ and Gallery/<Name>/videos/ folder that
           already exists. Run this once before the first sort, and again
           any time you've manually added/removed photos in Gallery folders
           directly, or if the database gets corrupted. This does NOT run
           automatically on every sort — you trigger it explicitly.

  sort   — takes a folder of new, unsorted images/videos, matches each
           face against the people already in the database (built by
           `index`), and copies matched files into that person's existing
           Gallery/<Name>/images or videos folder. Files with no match go
           to Gallery/Unsorted/images or videos instead — sorting NEVER
           creates a new named person folder on its own.

Both modes dedupe: `sort` dedupes the source folder before processing
(skip wasting GPU time on duplicates) and dedupes every folder it touched
in Gallery afterward.

Video matching samples frames rather than processing every frame:
  --video_sample middle (default) — 1 frame from the middle of the video
  --video_sample multi            — several frames spread across the video,
                                     slower but more likely to catch a face
                                     that's only visible part of the time

Reuses face_cluster.py's detection engine and dedupe.py's hashing logic,
same as face_sort.py.

Usage:
    python gallery_sort.py index --gallery_dir "D:/Gallery"
    python gallery_sort.py sort --gallery_dir "D:/Gallery" --source_dir "D:/Inbox"
"""

import argparse
import json
import os
import shutil
import sqlite3
import sys
from pathlib import Path

import dedupe as dedupe_mod
import face_cluster
from utils import ensure_dir, prompt_choice, prompt_path, prompt_yes_no, setup_logging

log = setup_logging("gallery_sort")

UNSORTED_NAME = "Unsorted"
DB_NAME = "gallery.db"


def _lazy_imports():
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

CREATE TABLE IF NOT EXISTS people (
    id INTEGER PRIMARY KEY,
    name TEXT UNIQUE,
    centroid_json TEXT,
    face_count INTEGER DEFAULT 0,
    weight_sum REAL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS media (
    id INTEGER PRIMARY KEY,
    path TEXT,
    sha1 TEXT UNIQUE,
    kind TEXT  -- 'image' or 'video'
);

CREATE TABLE IF NOT EXISTS faces (
    id INTEGER PRIMARY KEY,
    media_id INTEGER,
    person_id INTEGER,
    bbox TEXT,
    score REAL,
    embedding_json TEXT,
    FOREIGN KEY(media_id) REFERENCES media(id),
    FOREIGN KEY(person_id) REFERENCES people(id)
);

CREATE TABLE IF NOT EXISTS person_media (
    person_id INTEGER,
    media_id INTEGER,
    sha1 TEXT,
    PRIMARY KEY (person_id, media_id),
    FOREIGN KEY(person_id) REFERENCES people(id),
    FOREIGN KEY(media_id) REFERENCES media(id)
);
"""


def init_db(db_path: Path, wipe=False):
    conn = sqlite3.connect(str(db_path))
    if wipe:
        conn.executescript(
            "DROP TABLE IF EXISTS person_media; "
            "DROP TABLE IF EXISTS faces; "
            "DROP TABLE IF EXISTS media; "
            "DROP TABLE IF EXISTS people;"
        )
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
    return conn


def load_people_cache(conn, match_mode="centroid", per_face_cap=50):
    """Same cache shape as face_sort.py's, so its matching functions work unmodified."""
    cur = conn.cursor()
    cur.execute("SELECT id, name, centroid_json, face_count, weight_sum FROM people")
    people = {}
    for pid, name, centroid_json, face_count, weight_sum in cur.fetchall():
        centroid = (
            np.array(json.loads(centroid_json), dtype=np.float32)
            if centroid_json
            else None
        )
        people[pid] = {
            "folder_name": name,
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
    Returns (person_id, best_sim) for a confident match, or (None, best_sim) if
    unmatched — either because nothing cleared sim_thresh, or because the top two
    candidates were too close to call (ambiguous match, within `margin` of each
    other). Requiring a clear margin between 1st and 2nd place avoids confidently
    filing a photo under the wrong person when two people happen to look similar —
    a real "this is probably you but I'm not sure" case now correctly falls through
    to unmatched instead of guessing.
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
        return None, best_sim  # too close to a second candidate to be confident
    return best_pid, best_sim


def get_or_create_person(conn, name):
    cur = conn.cursor()
    cur.execute("SELECT id FROM people WHERE name = ?", (name,))
    row = cur.fetchone()
    if row:
        return row[0]
    cur.execute(
        "INSERT INTO people (name, centroid_json, face_count, weight_sum) VALUES (?, NULL, 0, 0)",
        (name,),
    )
    conn.commit()
    return cur.lastrowid


def update_person_with_face(conn, people_cache, pid, embedding, score=1.0):
    """
    Updates the running centroid weighted by detection confidence (`score`) instead
    of a plain unweighted average — a high-confidence, clear detection shifts the
    centroid more than a marginal, low-confidence one, so a handful of borderline
    detections can't drag a person's profile off-center.
    """
    info = people_cache[pid]
    old_weight = info["weight_sum"]
    new_centroid = (
        embedding.copy()
        if info["centroid"] is None
        else (
            (info["centroid"] * old_weight + embedding * score) / (old_weight + score)
        )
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


def record_media(conn, path, sha1, kind):
    conn.execute(
        "INSERT OR IGNORE INTO media (path, sha1, kind) VALUES (?, ?, ?)",
        (str(path), sha1, kind),
    )
    conn.commit()
    cur = conn.cursor()
    cur.execute("SELECT id FROM media WHERE sha1 = ?", (sha1,))
    return cur.fetchone()[0]


def record_face(conn, media_id, person_id, bbox, score, embedding):
    conn.execute(
        "INSERT INTO faces (media_id, person_id, bbox, score, embedding_json) VALUES (?, ?, ?, ?, ?)",
        (
            media_id,
            person_id,
            json.dumps([float(x) for x in bbox]),
            float(score),
            json.dumps(embedding.tolist()),
        ),
    )
    conn.commit()


def record_person_media(conn, person_id, media_id, sha1):
    conn.execute(
        "INSERT OR IGNORE INTO person_media (person_id, media_id, sha1) VALUES (?, ?, ?)",
        (person_id, media_id, sha1),
    )
    conn.commit()


def already_sorted(conn, pid, sha1):
    cur = conn.cursor()
    cur.execute(
        """SELECT 1 FROM person_media pm JOIN media m ON pm.media_id = m.id
           WHERE pm.person_id = ? AND m.sha1 = ?""",
        (pid, sha1),
    )
    return cur.fetchone() is not None


def copy_into_folder(src_path: Path, dest_dir: Path, sha1: str):
    ensure_dir(dest_dir)
    dest_path = dest_dir / src_path.name
    if dest_path.exists():
        if dest_path.stat().st_size == src_path.stat().st_size:
            return dest_path
        dest_path = dest_dir / f"{src_path.stem}_{sha1[:8]}{src_path.suffix}"
    shutil.copy2(src_path, dest_path)
    return dest_path


# -----------------------
# Video frame sampling
# -----------------------
def sample_video_frames(video_path: Path, mode="middle", num_frames=5):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise IOError(f"Cannot open video: {video_path}")

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count <= 0:
        cap.release()
        raise IOError(f"No frames found in: {video_path}")

    if mode == "middle":
        indices = [frame_count // 2]
    else:
        indices = sorted(
            set(int(frame_count * f) for f in np.linspace(0.1, 0.9, num_frames))
        )

    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        success, frame = cap.read()
        if success and frame is not None:
            frames.append(frame)
    cap.release()

    if not frames:
        raise IOError(f"Could not read any frames from: {video_path}")
    return frames


# -----------------------
# Index mode — rebuild DB from existing Gallery folders
# -----------------------
def index_gallery(
    gallery_dir, video_sample="middle", device=None, det_thresh=0.5, min_face_size=40
):
    _lazy_imports()
    gallery_dir = Path(gallery_dir)
    db_path = gallery_dir / DB_NAME
    conn = init_db(db_path, wipe=True)  # full rebuild — safest for corruption recovery
    engine = face_cluster.FaceEngine(
        device=device, det_thresh=det_thresh, min_face_size=min_face_size
    )

    people_cache = {}
    person_dirs = sorted(
        p for p in gallery_dir.iterdir() if p.is_dir() and p.name != UNSORTED_NAME
    )
    log.info(f"Indexing {len(person_dirs)} person folder(s) in {gallery_dir}")

    total_faces = 0
    for person_dir in person_dirs:
        name = person_dir.name
        pid = get_or_create_person(conn, name)
        people_cache[pid] = {
            "folder_name": name,
            "centroid": None,
            "face_count": 0,
            "weight_sum": 0.0,
            "embeddings": [],
        }

        images_dir = person_dir / "images"
        videos_dir = person_dir / "videos"

        if images_dir.is_dir():
            for img_path in sorted(
                p
                for p in images_dir.iterdir()
                if p.suffix.lower() in face_cluster.IMAGE_EXTS
            ):
                total_faces += _index_image(conn, people_cache, pid, engine, img_path)

        if videos_dir.is_dir():
            for vid_path in sorted(
                p
                for p in videos_dir.iterdir()
                if p.suffix.lower() in dedupe_mod.VIDEO_EXTS
            ):
                total_faces += _index_video(
                    conn, people_cache, pid, engine, vid_path, video_sample
                )

        log.info(f"  {name}: {people_cache[pid]['face_count']} face(s) indexed")

    conn.close()
    log.info(
        f"Indexing done. {len(person_dirs)} people, {total_faces} total face(s). DB at: {db_path}"
    )


def _index_image(conn, people_cache, pid, engine, img_path):
    try:
        sha1 = face_cluster.sha1_of_file(img_path)
        with Image.open(img_path) as im:
            width, height = im.size
        media_id = record_media(conn, img_path, sha1, "image")

        bgr = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            bgr = cv2.cvtColor(
                np.array(Image.open(img_path).convert("RGB")), cv2.COLOR_RGB2BGR
            )

        results = engine.detect(bgr)
        count = 0
        for r in results:
            if r["embedding"] is None:
                continue
            update_person_with_face(
                conn, people_cache, pid, r["embedding"], score=r["score"]
            )
            record_face(conn, media_id, pid, r["bbox"], r["score"], r["embedding"])
            count += 1
        record_person_media(conn, pid, media_id, sha1)
        return count
    except Exception as e:
        log.error(f"Error indexing {img_path}: {e}")
        return 0


def _index_video(conn, people_cache, pid, engine, vid_path, video_sample):
    try:
        sha1 = face_cluster.sha1_of_file(vid_path)
        media_id = record_media(conn, vid_path, sha1, "video")
        frames = sample_video_frames(vid_path, mode=video_sample)

        count = 0
        for bgr in frames:
            results = engine.detect(bgr)
            for r in results:
                if r["embedding"] is None:
                    continue
                update_person_with_face(
                    conn, people_cache, pid, r["embedding"], score=r["score"]
                )
                record_face(conn, media_id, pid, r["bbox"], r["score"], r["embedding"])
                count += 1
        record_person_media(conn, pid, media_id, sha1)
        return count
    except Exception as e:
        log.error(f"Error indexing {vid_path}: {e}")
        return 0


# -----------------------
# Sort mode — match incoming files against the indexed DB
# -----------------------
def predupe_source(source_dir: Path):
    log.info("Pre-sort dedupe: scanning source folder...")
    kept_images, dup_i, corrupt_i = dedupe_mod.find_duplicates(
        str(source_dir) + os.sep, tuple(face_cluster.IMAGE_EXTS), dedupe_mod.hash_image
    )
    kept_videos, dup_v, corrupt_v = dedupe_mod.find_duplicates(
        str(source_dir) + os.sep, tuple(dedupe_mod.VIDEO_EXTS), dedupe_mod.hash_video
    )
    log.info(
        f"Pre-sort dedupe: {len(kept_images)} unique image(s), {len(kept_videos)} unique video(s) to process. "
        f"Skipped {len(dup_i) + len(dup_v)} duplicate(s), {len(corrupt_i) + len(corrupt_v)} corrupt file(s)."
    )
    return [Path(p) for p in kept_images], [Path(p) for p in kept_videos]


def postdedupe_touched_folders(touched_folders):
    log.info("Post-sort dedupe: checking touched folders for duplicate copies...")
    removed_total = 0
    for folder in touched_folders:
        if not folder.is_dir():
            continue
        hash_func = (
            dedupe_mod.hash_video if folder.name == "videos" else dedupe_mod.hash_image
        )
        exts = (
            tuple(dedupe_mod.VIDEO_EXTS)
            if folder.name == "videos"
            else tuple(face_cluster.IMAGE_EXTS)
        )
        _, duplicates, _ = dedupe_mod.find_duplicates(
            str(folder) + os.sep, exts, hash_func
        )
        for dup_path in duplicates:
            try:
                os.remove(dup_path)
                removed_total += 1
                log.info(f"Removed duplicate: {dup_path}")
            except OSError as e:
                log.warning(f"Could not remove duplicate {dup_path}: {e}")
    log.info(f"Post-sort dedupe done. {removed_total} duplicate file(s) removed.")


def run_sort(
    source_dir,
    gallery_dir,
    video_sample="middle",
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
    gallery_dir = Path(gallery_dir)
    db_path = gallery_dir / DB_NAME
    if not db_path.exists():
        log.error(
            f"No database found at {db_path}. Run 'index' mode first to build it "
            f'from your existing Gallery folders: python gallery_sort.py index --gallery_dir "{gallery_dir}"'
        )
        return

    conn = init_db(db_path, wipe=False)
    people_cache = load_people_cache(conn, match_mode, per_face_cap)
    if not people_cache:
        log.warning(
            "No people in the database yet — everything will go to Unsorted/. Run 'index' mode first."
        )

    if do_predupe:
        image_paths, video_paths = predupe_source(source_dir)
    else:
        image_paths = sorted(
            p
            for p in source_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in face_cluster.IMAGE_EXTS
        )
        video_paths = sorted(
            p
            for p in source_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in dedupe_mod.VIDEO_EXTS
        )

    log.info(f"{len(image_paths)} image(s), {len(video_paths)} video(s) to sort")

    engine = face_cluster.FaceEngine(
        device=device, det_thresh=det_thresh, min_face_size=min_face_size
    )
    touched_folders = set()
    matched_count = 0
    unsorted_count = 0

    for img_path in image_paths:
        matched_names = _sort_image(
            conn,
            people_cache,
            engine,
            img_path,
            gallery_dir,
            match_mode,
            sim_thresh,
            margin,
            touched_folders,
        )
        if matched_names:
            matched_count += 1
        else:
            unsorted_count += 1

    for vid_path in video_paths:
        matched_names = _sort_video(
            conn,
            people_cache,
            engine,
            vid_path,
            gallery_dir,
            video_sample,
            match_mode,
            sim_thresh,
            margin,
            touched_folders,
        )
        if matched_names:
            matched_count += 1
        else:
            unsorted_count += 1

    conn.close()
    log.info(
        f"Sorting done. {matched_count} file(s) matched to known people, {unsorted_count} file(s) sent to {UNSORTED_NAME}/."
    )

    if do_postdedupe and touched_folders:
        postdedupe_touched_folders(touched_folders)

    log.info(f"Done. DB at: {db_path}")


def _sort_image(
    conn,
    people_cache,
    engine,
    img_path,
    gallery_dir,
    match_mode,
    sim_thresh,
    margin,
    touched_folders,
):
    try:
        sha1 = face_cluster.sha1_of_file(img_path)
        media_id = record_media(conn, img_path, sha1, "image")

        bgr = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            bgr = cv2.cvtColor(
                np.array(Image.open(img_path).convert("RGB")), cv2.COLOR_RGB2BGR
            )

        results = engine.detect(bgr)
        matched_pids = set()
        for r in results:
            if r["embedding"] is None:
                continue
            pid, sim = match_person(
                r["embedding"], people_cache, match_mode, sim_thresh, margin
            )
            if pid is not None:
                update_person_with_face(
                    conn, people_cache, pid, r["embedding"], score=r["score"]
                )
                record_face(conn, media_id, pid, r["bbox"], r["score"], r["embedding"])
                matched_pids.add(pid)

        if matched_pids:
            for pid in matched_pids:
                if already_sorted(conn, pid, sha1):
                    continue
                dest_dir = gallery_dir / people_cache[pid]["folder_name"] / "images"
                copy_into_folder(img_path, dest_dir, sha1)
                record_person_media(conn, pid, media_id, sha1)
                touched_folders.add(dest_dir)
            return [people_cache[pid]["folder_name"] for pid in matched_pids]
        else:
            dest_dir = gallery_dir / UNSORTED_NAME / "images"
            copy_into_folder(img_path, dest_dir, sha1)
            touched_folders.add(dest_dir)
            return []
    except Exception as e:
        log.error(f"Error sorting {img_path}: {e}")
        return []


def _sort_video(
    conn,
    people_cache,
    engine,
    vid_path,
    gallery_dir,
    video_sample,
    match_mode,
    sim_thresh,
    margin,
    touched_folders,
):
    try:
        sha1 = face_cluster.sha1_of_file(vid_path)
        media_id = record_media(conn, vid_path, sha1, "video")
        frames = sample_video_frames(vid_path, mode=video_sample)

        matched_pids = set()
        for bgr in frames:
            results = engine.detect(bgr)
            for r in results:
                if r["embedding"] is None:
                    continue
                pid, sim = match_person(
                    r["embedding"], people_cache, match_mode, sim_thresh, margin
                )
                if pid is not None:
                    update_person_with_face(
                        conn, people_cache, pid, r["embedding"], score=r["score"]
                    )
                    record_face(
                        conn, media_id, pid, r["bbox"], r["score"], r["embedding"]
                    )
                    matched_pids.add(pid)

        if matched_pids:
            for pid in matched_pids:
                if already_sorted(conn, pid, sha1):
                    continue
                dest_dir = gallery_dir / people_cache[pid]["folder_name"] / "videos"
                copy_into_folder(vid_path, dest_dir, sha1)
                record_person_media(conn, pid, media_id, sha1)
                touched_folders.add(dest_dir)
            return [people_cache[pid]["folder_name"] for pid in matched_pids]
        else:
            dest_dir = gallery_dir / UNSORTED_NAME / "videos"
            copy_into_folder(vid_path, dest_dir, sha1)
            touched_folders.add(dest_dir)
            return []
    except Exception as e:
        log.error(f"Error sorting {vid_path}: {e}")
        return []


# -----------------------
# Interactive + CLI entry points
# -----------------------
def run_interactive():
    print("=== Gallery Sorter (persistent, named folders, images + videos) ===")
    action = prompt_choice(
        "What do you want to do?",
        {"1": "Sort new files into Gallery", "2": "(Re)index Gallery from scratch"},
    )

    gallery_dir = prompt_path(
        "Enter the Gallery folder path (contains Name/images, Name/videos)"
    )

    if action == "2":
        video_sample = prompt_choice(
            "Video frame sampling for indexing:",
            {
                "1": "Middle frame only (fast, default)",
                "2": "Multiple frames (slower, more thorough)",
            },
        )
        video_sample = "middle" if video_sample == "1" else "multi"
        index_gallery(gallery_dir, video_sample=video_sample)
        return

    source_dir = prompt_path("Enter the folder of new photos/videos to sort")
    video_sample = prompt_choice(
        "Video frame sampling for matching:",
        {
            "1": "Middle frame only (fast, default)",
            "2": "Multiple frames (slower, more thorough)",
        },
    )
    video_sample = "middle" if video_sample == "1" else "multi"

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
        "Run dedupe on touched Gallery folders after sorting?", default=True
    )

    run_sort(
        source_dir,
        gallery_dir,
        video_sample=video_sample,
        match_mode=match_mode,
        sim_thresh=sim_thresh,
        margin=margin,
        do_predupe=do_predupe,
        do_postdedupe=do_postdedupe,
    )


def main():
    if len(sys.argv) > 1:
        parser = argparse.ArgumentParser(
            description="Sort photos/videos into an existing named Gallery structure"
        )
        subparsers = parser.add_subparsers(dest="command", required=True)

        p_index = subparsers.add_parser(
            "index", help="(Re)build the database from existing Gallery folders"
        )
        p_index.add_argument("--gallery_dir", required=True)
        p_index.add_argument(
            "--video_sample", choices=["middle", "multi"], default="middle"
        )
        p_index.add_argument("--device", default=None)
        p_index.add_argument(
            "--det_thresh",
            type=float,
            default=0.5,
            help="InsightFace detection confidence cutoff",
        )
        p_index.add_argument(
            "--min_face_size",
            type=int,
            default=40,
            help="drop detected faces smaller than this many pixels",
        )

        p_sort = subparsers.add_parser("sort", help="Sort new files into Gallery")
        p_sort.add_argument("--source_dir", required=True)
        p_sort.add_argument("--gallery_dir", required=True)
        p_sort.add_argument(
            "--video_sample", choices=["middle", "multi"], default="middle"
        )
        p_sort.add_argument(
            "--match_mode", choices=["centroid", "per_face"], default="centroid"
        )
        p_sort.add_argument("--sim_thresh", type=float, default=0.45)
        p_sort.add_argument(
            "--margin",
            type=float,
            default=0.08,
            help="required gap between best and second-best match to accept it",
        )
        p_sort.add_argument("--per_face_cap", type=int, default=50)
        p_sort.add_argument("--device", default=None)
        p_sort.add_argument(
            "--det_thresh",
            type=float,
            default=0.5,
            help="InsightFace detection confidence cutoff",
        )
        p_sort.add_argument(
            "--min_face_size",
            type=int,
            default=40,
            help="drop detected faces smaller than this many pixels",
        )
        p_sort.add_argument("--no_predupe", action="store_true")
        p_sort.add_argument("--no_postdedupe", action="store_true")

        args = parser.parse_args()

        if args.command == "index":
            index_gallery(
                args.gallery_dir,
                video_sample=args.video_sample,
                device=args.device,
                det_thresh=args.det_thresh,
                min_face_size=args.min_face_size,
            )
        else:
            run_sort(
                args.source_dir,
                args.gallery_dir,
                video_sample=args.video_sample,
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
