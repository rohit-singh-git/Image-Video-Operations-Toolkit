"""
face_cluster.py — GPU-accelerated face detection & clustering (optional module).

Scans a folder of images, detects faces (RetinaFace via InsightFace),
computes ArcFace embeddings, stores everything in a SQLite DB, clusters
faces into "same person" groups via FAISS, and optionally exports full
original images into per-cluster folders so you can browse "all photos of
person X" directly.

This module has much heavier dependencies than the rest of the toolkit
(torch, faiss, insightface, onnxruntime) and benefits a lot from a GPU.
See README.md for install instructions (it's kept as an optional extra).

Runs interactively (python face_cluster.py) or with CLI flags for scripting:
    python face_cluster.py --photos_dir /path/to/photos --output_dir ./photo_db --export_clusters
"""

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

from utils import ensure_dir, prompt_path, prompt_yes_no, setup_logging

log = setup_logging("face_cluster")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}


def _lazy_imports():
    """
    Heavy deps are imported lazily, inside this function, so the rest of the
    toolkit (main.py, other modules) can be used without torch/faiss/
    insightface installed at all — only face_cluster.py needs them.
    """
    global cv2, np, torch, Image, ExifTags, FaceAnalysis, tqdm, faiss
    import cv2
    import numpy as np
    import torch
    from PIL import Image, ExifTags
    from insightface.app import FaceAnalysis
    from tqdm import tqdm
    import faiss


# -----------------------
# Utilities
# -----------------------
def is_image_file(p: Path):
    return p.suffix.lower() in IMAGE_EXTS


def sha1_of_file(path: Path, block_size=65536):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block_size), b""):
            h.update(chunk)
    return h.hexdigest()


def make_thumbnail(image_path: Path, thumb_path: Path, size=(360, 360)):
    thumb_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with Image.open(image_path) as im:
            im.thumbnail(size)
            if im.mode != "RGB":
                im = im.convert("RGB")
            im.save(thumb_path, format="JPEG", quality=85)
    except Exception as e:
        log.warning(f"Thumbnail error {image_path}: {e}")


def extract_exif(image_path: Path):
    data = {"datetime": None, "gps": None}
    try:
        with Image.open(image_path) as img:
            exif = img._getexif()
            if not exif:
                return data
            exif_data = {}
            for tag, value in exif.items():
                decoded = ExifTags.TAGS.get(tag, tag)
                exif_data[decoded] = value
            dt = exif_data.get("DateTimeOriginal") or exif_data.get("DateTime")
            if dt:
                try:
                    data["datetime"] = datetime.strptime(
                        dt, "%Y:%m:%d %H:%M:%S"
                    ).isoformat()
                except Exception:
                    data["datetime"] = dt
            gps = exif_data.get("GPSInfo")
            if gps:

                def _conv(v):
                    d = v[0][0] / v[0][1]
                    m = v[1][0] / v[1][1]
                    s = v[2][0] / v[2][1]
                    return d + (m / 60.0) + (s / 3600.0)

                try:
                    lat = _conv(gps[2])
                    lon = _conv(gps[4])
                    if gps[1] == "S":
                        lat = -lat
                    if gps[3] == "W":
                        lon = -lon
                    data["gps"] = (lat, lon)
                except Exception:
                    data["gps"] = None
    except Exception:
        pass
    return data


# -----------------------
# DB
# -----------------------
SCHEMA_SQL = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS images (
    id INTEGER PRIMARY KEY,
    path TEXT UNIQUE,
    sha1 TEXT UNIQUE,
    datetime TEXT,
    gps TEXT,
    width INTEGER,
    height INTEGER,
    thumbnail_path TEXT
);

CREATE TABLE IF NOT EXISTS faces (
    id INTEGER PRIMARY KEY,
    image_id INTEGER,
    bbox TEXT,
    score REAL,
    crop_path TEXT,
    embedding_json TEXT,
    cluster_id INTEGER DEFAULT -1,
    FOREIGN KEY(image_id) REFERENCES images(id)
);

CREATE INDEX IF NOT EXISTS idx_faces_cluster ON faces(cluster_id);
"""


def init_db(db_path: Path):
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cur.executescript(SCHEMA_SQL)
    conn.commit()
    return conn


def insert_image(conn, path, sha1, datetime_str, gps, width, height, thumbnail_path):
    cur = conn.cursor()
    gps_json = json.dumps(gps) if gps else None
    cur.execute(
        """INSERT OR IGNORE INTO images (path, sha1, datetime, gps, width, height, thumbnail_path)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (str(path), sha1, datetime_str, gps_json, width, height, str(thumbnail_path)),
    )
    conn.commit()
    cur.execute("SELECT id FROM images WHERE sha1 = ?", (sha1,))
    row = cur.fetchone()
    return row[0] if row else None


def insert_face(conn, image_id, bbox, score, crop_path, embedding):
    cur = conn.cursor()
    emb_json = json.dumps(embedding.tolist())
    bbox_json = json.dumps([float(x) for x in bbox])
    cur.execute(
        """INSERT INTO faces (image_id, bbox, score, crop_path, embedding_json, cluster_id)
           VALUES (?, ?, ?, ?, ?, -1)""",
        (image_id, bbox_json, float(score), str(crop_path), emb_json),
    )
    conn.commit()
    return cur.lastrowid


# -----------------------
# Face pipeline (InsightFace)
# -----------------------
class FaceEngine:
    def __init__(
        self, device: str = None, det_thresh: float = 0.5, min_face_size: int = 40
    ):
        """
        det_thresh    — InsightFace's own detection confidence cutoff. Faces below this
                         aren't returned by the model at all.
        min_face_size — extra filter applied AFTER detection: drops any face whose
                         bounding box is smaller than this many pixels on its shorter
                         side. Small/distant/background faces tend to produce noisy,
                         unreliable embeddings even when det_score clears det_thresh —
                         filtering them out reduces false matches without needing a
                         higher det_thresh (which would also drop real, valid faces
                         that are just small in frame).
        """
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        log.info(f"Using device: {self.device}")

        self.min_face_size = min_face_size

        models_root = os.path.expanduser("~/.insightface/models")
        providers = [
            "CUDAExecutionProvider" if "cuda" in self.device else "CPUExecutionProvider"
        ]
        self.app = FaceAnalysis(root=models_root, name="buffalo_l", providers=providers)
        self.app.prepare(
            ctx_id=0 if "cuda" in self.device else -1,
            det_thresh=det_thresh,
            det_size=(640, 640),
        )

    def detect(self, bgr_image):
        faces = self.app.get(np.asarray(bgr_image))
        results = []
        for f in faces:
            bbox = [float(x) for x in f.bbox]
            score = float(getattr(f, "det_score", getattr(f, "score", 0.0)))
            emb = (
                np.array(f.embedding, dtype=np.float32)
                if getattr(f, "embedding", None) is not None
                else None
            )

            width = bbox[2] - bbox[0]
            height = bbox[3] - bbox[1]
            if min(width, height) < self.min_face_size:
                continue  # too small to trust — likely background/distant face, noisy embedding

            results.append({"bbox": bbox, "score": score, "embedding": emb})
        return results


# -----------------------
# FAISS clustering
# -----------------------
def cluster_faiss(embs, sim_thresh=0.5, top_k=20):
    """Each connected component of neighbors >= sim_thresh becomes a cluster."""
    if embs is None or len(embs) == 0:
        return np.array([], dtype=int)

    embs = embs.astype("float32")
    faiss.normalize_L2(embs)

    index = faiss.IndexFlatIP(embs.shape[1])
    index.add(embs)

    k = min(top_k, embs.shape[0])
    D, I = index.search(embs, k=k)
    N = embs.shape[0]

    parent = list(range(N))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(N):
        for sim, j in zip(D[i], I[i]):
            if sim >= sim_thresh and i != j:
                union(i, int(j))

    clusters = {}
    for i in range(N):
        r = find(i)
        clusters.setdefault(r, []).append(i)

    labels = np.full(N, -1, dtype=int)
    for cid, members in enumerate(clusters.values()):
        for m in members:
            labels[m] = cid
    return labels


# -----------------------
# Export clusters to folders (original images)
# -----------------------
def export_clusters_to_folders(output_dir: Path, db_path: Path):
    """Copies full original images into per-cluster folders under output_dir/clusters/."""
    clusters_root = ensure_dir(output_dir / "clusters")

    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cur.execute("""SELECT faces.cluster_id, images.path, images.sha1
           FROM faces JOIN images ON faces.image_id = images.id""")
    rows = cur.fetchall()
    conn.close()

    mapping = {}
    sha_map = {}
    for cluster_id, path, sha in rows:
        if path is None:
            continue
        mapping.setdefault(cluster_id, set()).add(path)
        sha_map[path] = sha

    summary = {}
    for cluster_id, paths in mapping.items():
        folder_name = f"person_{cluster_id}" if cluster_id != -1 else "unclustered"
        folder = ensure_dir(clusters_root / folder_name)
        copied = []
        for p in paths:
            try:
                src = Path(p)
                if not src.exists():
                    continue
                sha = sha_map.get(p)
                dst_name = src.name
                dst_path = folder / dst_name
                if dst_path.exists():
                    if sha and dst_path.stat().st_size == src.stat().st_size:
                        copied.append(str(dst_path.relative_to(output_dir)))
                        continue
                    dst_name = f"{src.stem}_{sha}{src.suffix}"
                    dst_path = folder / dst_name
                shutil.copy2(src, dst_path)
                copied.append(str(dst_path.relative_to(output_dir)))
            except Exception as e:
                log.error(f"Failed to copy {p}: {e}")
        summary[str(cluster_id)] = copied

    with open(clusters_root / "clusters.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    log.info(f"Exported clusters to {clusters_root} (clusters.json included)")
    return summary


# -----------------------
# Main pipeline
# -----------------------
def scan_images(photos_dir: Path):
    images = []
    for root, _, files in os.walk(photos_dir):
        for f in files:
            p = Path(root) / f
            if is_image_file(p):
                images.append(p)
    images.sort()
    return images


def process_images(
    photos_dir: Path,
    output_dir: Path,
    db_name="photos.db",
    device=None,
    sim_thresh=0.4,
    top_k=20,
    export_clusters=False,
):
    output_dir = ensure_dir(output_dir)
    thumbs_dir = ensure_dir(output_dir / "thumbnails")
    crops_dir = ensure_dir(output_dir / "crops")
    db_path = output_dir / db_name
    conn = init_db(db_path)
    engine = FaceEngine(device=device)

    image_paths = scan_images(photos_dir)
    log.info(f"Found {len(image_paths)} images")

    face_embeddings, face_row_ids = [], []

    for img_path in tqdm(image_paths, desc="Images"):
        try:
            sha1 = sha1_of_file(img_path)
            with Image.open(img_path) as im:
                width, height = im.size
                exif = extract_exif(img_path)
            thumb_path = thumbs_dir / (sha1 + ".jpg")
            if not thumb_path.exists():
                make_thumbnail(img_path, thumb_path)

            image_id = insert_image(
                conn,
                img_path,
                sha1,
                exif["datetime"],
                exif["gps"],
                width,
                height,
                thumb_path,
            )

            bgr = cv2.imdecode(
                np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR
            )
            if bgr is None:
                bgr = cv2.cvtColor(
                    np.array(Image.open(img_path).convert("RGB")), cv2.COLOR_RGB2BGR
                )

            results = engine.detect(bgr)
            if not results:
                continue

            for fidx, r in enumerate(results):
                bbox, score, emb = r["bbox"], r["score"], r["embedding"]
                if emb is None:
                    continue

                crop_fname = f"{sha1}_face{fidx}.jpg"
                crop_path = crops_dir / crop_fname
                x1, y1, x2, y2 = map(int, bbox)
                h, w = bgr.shape[:2]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w - 1, x2), min(h - 1, y2)
                crop_bgr = bgr[y1:y2, x1:x2]
                if crop_bgr.size != 0:
                    Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)).save(
                        crop_path, "JPEG", quality=90
                    )

                rowid = insert_face(conn, image_id, bbox, score, crop_path, emb)
                face_row_ids.append(rowid)
                face_embeddings.append(emb)
        except Exception as e:
            log.error(f"Error processing {img_path}: {e}")

    if not face_embeddings:
        log.info("No faces detected.")
        conn.close()
        return

    embs = np.vstack(face_embeddings)
    log.info(f"Total faces: {embs.shape[0]}")

    labels = cluster_faiss(embs, sim_thresh=sim_thresh, top_k=top_k)

    cur = conn.cursor()
    for rowid, lbl in zip(face_row_ids, labels):
        cur.execute(
            "UPDATE faces SET cluster_id = ? WHERE id = ?", (int(lbl), int(rowid))
        )
    conn.commit()

    unique, counts = np.unique(labels, return_counts=True)
    log.info(f"Clustering summary: {dict(zip(unique.tolist(), counts.tolist()))}")

    conn.close()

    if export_clusters:
        export_clusters_to_folders(output_dir, db_path)

    log.info(f"Done. DB at: {db_path}")


# -----------------------
# Interactive + CLI entry points
# -----------------------
def run_interactive():
    _lazy_imports()
    print("=== Face Detection & Clustering (GPU-accelerated, optional module) ===")
    photos_dir = prompt_path("Enter the folder path containing photos")
    output_dir = prompt_path(
        "Enter the output folder for the DB/thumbnails/crops (created if missing)",
        must_exist=False,
    )
    export_clusters = prompt_yes_no(
        "Export full original images into per-cluster folders too?", default=True
    )
    process_images(photos_dir, output_dir, export_clusters=export_clusters)


def main():
    if len(sys.argv) > 1:
        _lazy_imports()
        parser = argparse.ArgumentParser(description="GPU face detection & clustering")
        parser.add_argument("--photos_dir", required=True, help="path to photos folder")
        parser.add_argument("--output_dir", default="./photo_db", help="output dir")
        parser.add_argument("--db_name", default="photos.db", help="sqlite db name")
        parser.add_argument(
            "--device", default=None, help="'cuda' or 'cpu' (auto-detected if omitted)"
        )
        parser.add_argument(
            "--sim_thresh",
            type=float,
            default=0.4,
            help="similarity threshold for clustering",
        )
        parser.add_argument(
            "--top_k", type=int, default=20, help="neighbors to search in FAISS"
        )
        parser.add_argument(
            "--export_clusters",
            action="store_true",
            help="copy originals into per-cluster folders",
        )
        args = parser.parse_args()

        photos_dir = Path(args.photos_dir)
        if not photos_dir.exists():
            log.error(f"photos_dir not found: {photos_dir}")
            sys.exit(1)
        process_images(
            photos_dir,
            Path(args.output_dir),
            db_name=args.db_name,
            device=args.device,
            sim_thresh=args.sim_thresh,
            top_k=args.top_k,
            export_clusters=args.export_clusters,
        )
    else:
        run_interactive()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nCancelled.")
