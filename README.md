# Image/Video Operations Toolkit

A small, no-hardcoded-paths CLI toolkit for organizing, deduplicating, renaming,
and applying effects to your local image/video collections. Every script asks
you for the paths and options it needs — nothing runs against a path baked
into the code.

```
Image-Video-Operations-Toolkit/
├── main.py              # CLI menu-driven entry point
├── app.py               # Streamlit web UI (9 tabs, one per tool)
├── utils.py             # shared helpers (paths, prompts, extensions, logging)
├── separate_media.py    # sort files into Images/ Videos/ Others/
├── dedupe.py            # find & copy out unique images/videos
├── rename.py            # bulk rename to a numbered sequence
├── effects.py           # grayscale / cartoonize images
├── face_sort.py         # sort photos into new auto-numbered person folders, persistently
├── gallery_sort.py      # sort into an EXISTING named Gallery (images+videos), persistently
├── face_cluster.py      # legacy: one-shot GPU face detection & clustering
├── check_gpu.py         # diagnostic: verify torch/onnxruntime actually use your GPU
└── pyproject.toml       # dependency metadata (base + optional 'faces' extra, CUDA torch index)
```

## Requirements

**For CLI only:**
```bash
pip install opencv-python-headless pillow imagehash
```

**For Streamlit web UI (optional):**
```bash
pip install streamlit
```

Or just use `uv sync` below (recommended) — it handles everything.

(`opencv-python-headless` is enough — no GUI display needed for any script.)

---

## Setup with `uv` (recommended — fully self-contained)

If you use [`uv`](https://docs.astral.sh/uv/), you can keep the entire
project — Python version, virtual environment, and dependencies — isolated
inside this one folder. Nothing touches your system Python.

**1. Move into the toolkit folder:**
```bash
cd Image-Video-Operations-Toolkit
```

**2. Initialize a uv project here** (only needed once; creates `pyproject.toml`):
```bash
uv init --no-readme .
```
(Skip this step if you already have a `pyproject.toml` — uv will just use it.)

**3. Pin a Python version for this project** (creates a local, self-contained interpreter — optional but recommended):
```bash
uv python pin 3.12
```

**4. Add the dependencies** (this creates `.venv/` inside the folder and locks versions in `uv.lock`):
```bash
uv sync
```
This installs the base toolkit deps only (`opencv-python-headless`, `pillow`,
`imagehash`) — enough for everything except face clustering.

**Only if you want face detection/sorting/clustering** (heavier, GPU-recommended —
see [face_sort.py](#5-face_sortpy-optional--sort-photos-by-person-persistently-with-dedupe)
and [face_cluster.py](#6-face_clusterpy-optional-legacy--one-shot-face-detection--clustering) below):
```bash
uv sync --extra faces
```

**5. Run any script through uv** — no manual `source .venv/bin/activate` needed,
`uv run` handles the venv for you automatically:

**CLI menu:**
```bash
uv run main.py
```

**Streamlit web UI:**
```bash
uv run streamlit run app.py
```

**Standalone scripts:**
```bash
uv run separate_media.py "/path/to/folder" --copy --recursive
uv run dedupe.py
uv run rename.py
uv run effects.py
uv run face_sort.py --source_dir "/path/to/photos" --people_dir ./sorted_people   # needs: uv sync --extra faces
uv run face_cluster.py --photos_dir "/path/to/photos" --export_clusters           # needs: uv sync --extra faces
```

After this, your folder looks like:
```
Image-Video-Operations-Toolkit/
├── .venv/              # isolated environment, created by uv, lives only here
├── .python-version     # pinned Python version for this project
├── pyproject.toml      # project + dependency metadata
├── uv.lock             # exact locked dependency versions
├── main.py
├── utils.py
├── separate_media.py
├── dedupe.py
├── rename.py
├── effects.py
└── README.md
```

**Why this is useful:** the whole environment — interpreter, venv, and
dependencies — is self-contained in this one folder. To move the project to
another machine, copy the folder and run:
```bash
uv sync
```
which recreates `.venv/` exactly from `uv.lock`, no manual pip installs
needed. To remove the project entirely, just delete the folder — nothing
was installed outside of it.

If you'd rather not use a `pyproject.toml`/project setup at all and just want
a quick throwaway environment, `uv venv` + `uv pip install` works the same
way as regular `venv`/`pip`, just faster:
```bash
uv venv
uv pip install opencv-python-headless pillow imagehash
uv run main.py
```

---

## GPU setup — read this if `face_sort.py`/`face_cluster.py` aren't using your GPU

There are two separate causes, and both need to be right — torch handles
face *embedding*, onnxruntime handles face *detection*, and each can
independently end up on CPU.

**Cause 1 — torch defaults to a CPU-only build.** `pip install torch` and
`uv add torch` both install the **CPU-only** build of PyTorch by default —
the GPU-enabled build isn't on plain PyPI, it lives on PyTorch's own
package index and is keyed to a specific CUDA version. If you installed
torch the plain way, it will silently run on CPU with no error, just much
slower.

**Cause 2 — `onnxruntime` and `onnxruntime-gpu` conflict silently.**
`insightface` (used for face detection) depends on plain `onnxruntime`
internally, unconditionally — installing `onnxruntime-gpu` alongside it
doesn't remove that dependency, since they're different package names to
the resolver. Both end up installed side by side, and whichever one
`onnxruntime`'s internal dispatch picks up first silently decides whether
detection runs on CPU or GPU — installing `onnxruntime-gpu` is no guarantee
it's actually the one being used.

**Cause 3 — `onnxruntime-gpu` doesn't bundle its own CUDA/cuDNN DLLs.**
Unlike torch (which ships its own copies of the CUDA libraries it needs
inside the pip wheel), `onnxruntime-gpu` expects the matching CUDA/cuDNN
DLLs to already be available on your system. Leaving `onnxruntime-gpu`
unpinned can also resolve to a build compiled against a *newer* CUDA major
version than you have — you'll see an error like:
```
Error loading "...\onnxruntime_providers_cuda.dll" which depends on
"cublasLt64_13.dll" which is missing.
Applied providers: ['CPUExecutionProvider']
```
That specific message means your installed `onnxruntime-gpu` was built for
CUDA 13, while everything else here targets CUDA 12.4 — it silently falls
back to CPU instead of erroring loudly.

**Fix with `uv` (recommended):** the `pyproject.toml` in this project
already handles all three:
- Points `torch` at PyTorch's CUDA 12.4 index instead of PyPI, so
  `uv sync --extra faces` gets the GPU build automatically. If your system
  has a different CUDA driver version, edit the `cu124` in
  `pyproject.toml`'s `[[tool.uv.index]]` section to match yours (`cu121`,
  `cu126`, etc. — check https://pytorch.org/get-started/locally/ for the
  right tag for your driver).
- Uses `[tool.uv] override-dependencies` to force insightface's internal
  `onnxruntime` requirement to only apply on macOS — the same platform
  split used for our own explicit `onnxruntime`/`onnxruntime-gpu` entries —
  so on Linux/Windows only `onnxruntime-gpu` ever actually gets installed,
  with no plain `onnxruntime` silently riding along.
- Pins `onnxruntime-gpu==1.19.2`, a version built against CUDA 12.x (matching
  the torch index), instead of leaving it unpinned and at risk of resolving
  to a CUDA-13-targeted build.
- Adds `nvidia-cublas-cu12` and `nvidia-cudnn-cu12` as explicit dependencies
  — these pip packages contain the actual CUDA/cuDNN DLLs `onnxruntime-gpu`
  needs at runtime, so you don't need a separate system-wide CUDA Toolkit
  install just for this.

Just run:
```bash
uv sync --extra faces
```

**Fix with plain `pip`** (more manual — `pip` has no equivalent to
`override-dependencies`, so order and explicit uninstalls matter):
```bash
# Uninstall any CPU-only torch first
pip uninstall torch

# Install the CUDA build explicitly (cu124 shown — match to your driver,
# see https://pytorch.org/get-started/locally/)
pip install torch --index-url https://download.pytorch.org/whl/cu124

# Install insightface and its deps first...
pip install insightface faiss-cpu numpy tqdm imagehash

# ...THEN force a matching onnxruntime-gpu version in last, since insightface's
# install may have pulled in plain onnxruntime as a side effect, and an
# unpinned onnxruntime-gpu can resolve to a CUDA-13-targeted build that won't
# find your CUDA 12.4 DLLs:
pip uninstall -y onnxruntime
pip install onnxruntime-gpu==1.19.2

# Install the actual CUDA/cuDNN DLLs onnxruntime-gpu needs at runtime —
# it does not bundle these itself the way torch does:
pip install nvidia-cublas-cu12==12.4.* nvidia-cudnn-cu12
```

**Verify it worked** — run the included diagnostic script:
```bash
python check_gpu.py
```
It checks, in order: whether `nvidia-smi` can see your GPU at all (an OS/driver
issue if not); whether your installed `torch` build has CUDA support and can
see the GPU; and for `onnxruntime`, both whether `CUDAExecutionProvider` is
compiled in *and* whether it actually loads at runtime (installing the
optional `onnx` package — `pip install onnx` — enables this deeper check,
which is what catches the `cublasLt64_XX.dll` missing-DLL failure directly,
rather than just seeing the provider is nominally available). Each check
tells you exactly what to fix if it fails, rather than just pass/fail.

`face_sort.py`/`face_cluster.py` themselves auto-detect and print which
device they end up using (`[INFO] Using device: cuda` or `cpu`) at the start
of every run — worth glancing at that line even after fixing this.

---

## Quick start

### CLI (command-line menu)

The easiest way to use the toolkit via terminal is the menu:

```bash
python main.py
```

You'll see:

```
=== Image/Video Operations Toolkit ===

What do you want to do?
  1. Separate media by type (Images/Videos/Others)
  2. Remove duplicates (images/videos)
  3. Bulk rename files
  4. Apply image effects (grayscale/cartoonize)
  5. Sort into existing named Gallery (images+videos, persistent)
  6. Sort photos into new auto-numbered folders (persistent, GPU, with dedupe)
  7. Face detection & clustering — legacy one-shot (GPU)
  8. Exit
Enter choice (1/2/3/4/5/6/7/8):
```

Pick a number, and it hands off to the relevant module, prompting you for
whatever it needs (folder paths, options, confirmations). You never have to
edit any file to point it at your data.

### Web UI (Streamlit)

Prefer a graphical interface? Launch the Streamlit app instead:

```bash
streamlit run app.py
```

Opens in your browser at `http://localhost:8501`. Every tool has its own tab,
mirroring the layout of tools like AUTOMATIC1111's Stable Diffusion UI:

- **🖥️ Check GPU** — verify your GPU setup (nvidia-smi, torch CUDA, onnxruntime providers)
- **📂 Separate Media** — sort files into Images/, Videos/, (Others/)
- **🗑️ Dedupe** — find and remove duplicate images/videos by perceptual hash
- **✏️ Rename** — bulk rename files with a live preview before committing
- **🎨 Effects** — apply grayscale or cartoonize filters
- **🖼️ Gallery: Index** — (re)build the face database from your existing Gallery folders
- **📤 Gallery: Sort** — match new files against known people, sort into their folders
- **🧑 Face Sort** — persistent face-based sorting into auto-numbered person folders
- **🕸️ Face Cluster** — legacy one-shot face detection and clustering (no memory between runs)

Every knob you can set on the CLI — similarity thresholds, margin for ambiguity rejection,
detection confidence, min face size, device choice, video sampling mode — is exposed as a
slider or dropdown. Log output streams into a code block after each run, same as the terminal.

**Every module also runs standalone** if you'd rather skip both the menu and the UI:

```bash
python separate_media.py
python dedupe.py
python rename.py
python effects.py
# ... etc. Each script prompts you for what it needs.
```

---

## 1. `separate_media.py` — sort files by type

Scans a folder and moves (or copies) files into `Images/`, `Videos/`, and
optionally `Others/` subfolders, based on file extension.

**Recognizes:**
- Images: `.jpg .jpeg .png .gif .bmp .tiff .tif .webp .heic .heif .raw .cr2 .nef .svg .ico`
- Videos: `.mp4 .mov .avi .mkv .wmv .flv .webm .m4v .mpg .mpeg .3gp .ts .vob`

**Interactive mode:**
```bash
python separate_media.py
```
Prompts for: folder path → include subfolders? → copy instead of move? →
also move unrecognized files into `Others/`?

**CLI mode (for scripting/automation):**
```bash
python separate_media.py "/path/to/folder"
python separate_media.py "/path/to/folder" --copy
python separate_media.py "/path/to/folder" --recursive
python separate_media.py "/path/to/folder" --others
python separate_media.py "/path/to/folder" --copy --recursive --others
```

| Flag          | Effect                                                        |
|---------------|----------------------------------------------------------------|
| `--copy`      | Copy files instead of moving them (originals stay put)         |
| `--recursive` | Also process files inside subfolders                            |
| `--others`    | Unrecognized file types get moved into an `Others/` folder too  |

Without `--others`, unrecognized files (e.g. `.txt`, `.pdf`) are left exactly
where they are — nothing you don't understand gets touched.

Name collisions in the destination folder are handled automatically by
appending `_1`, `_2`, etc.

**Example:**
```bash
python separate_media.py "D:/Camera Uploads" --recursive --others
```
```
Done. Images: 812, Videos: 34, Others: 6, Skipped (left in place): 0
```

---

## 2. `dedupe.py` — find and pull out unique images/videos

Recursively scans a folder, perceptual-hashes every image (`imagehash.average_hash`)
and/or video (hashes the middle frame), and copies only the **unique** files
into an output folder you choose. Your original folder is **never modified** —
duplicates are simply not copied, and reported to you.

```bash
python dedupe.py
```
Prompts for:
1. What to dedupe — Images / Videos / Both
2. Source folder to scan
3. Output folder for unique files (created automatically if it doesn't exist)

**Example session:**
```
=== Duplicate Remover (Images/Videos) ===
What would you like to de-duplicate?
  1. Images
  2. Videos
  3. Both
Enter choice (1/2/3): 3
Enter the directory path to scan: /home/rohit/Photos
Enter the output directory for unique files (will be created if missing): /home/rohit/Photos_unique

Image de-duplication done. Kept 240, skipped 18 duplicate(s), 2 corrupt file(s). Saved to '/home/rohit/Photos_unique'. Input folder left unchanged.
Duplicates found (not copied):
  - /home/rohit/Photos/IMG_2044_copy.jpg
  - ...
Corrupt/unreadable files (skipped):
  - /home/rohit/Photos/broken.jpg
```

Notes:
- Perceptual hashing means near-identical images (same photo, re-saved/re-compressed)
  are caught, not just byte-for-byte duplicates.
- **When two files hash as duplicates, the larger file (by size) is kept**
  and the smaller one is treated as the duplicate. This avoids ending up
  with a heavily-compressed or lower-quality copy just because it happened
  to be scanned first — file size is used as a simple proxy for quality.
- Corrupt or unreadable files are flagged separately so you know to
  investigate them manually — they're never deleted.

---

## 3. `rename.py` — bulk rename to a numbered sequence

Renames every file directly inside a folder to `<prefix><number>.<ext>`.

```bash
python rename.py
```
Prompts for:
1. Folder path
2. Optional prefix (blank = just numbers: `0.jpg`, `1.jpg`, ...)
3. Starting index (default `0`)

Shows a preview of the first 5 renames and asks for confirmation before
touching anything:

```
=== Bulk Rename ===
Enter the folder path to rename files in: /home/rohit/Videos/trip
Enter a filename prefix (leave blank for none): trip_
Start numbering at (default 0): 1

6 file(s) will be renamed, e.g.:
  VID001.mp4  ->  trip_1.mp4
  VID002.mp4  ->  trip_2.mp4
  VID003.mp4  ->  trip_3.mp4
  VID004.mp4  ->  trip_4.mp4
  VID005.mp4  ->  trip_5.mp4
  ... and 1 more

Proceed with rename? [y/N]: y
Renamed 6/6 file(s). Mapping saved to: /home/rohit/Videos/trip/rename_log.csv
```

A `rename_log.csv` (original name → new name) is written into the folder
every time, so you can always reconstruct the original names if needed.
Files whose target name would collide with an existing file are skipped
(and reported), never overwritten.

---

## 4. `effects.py` — grayscale / cartoonize images

Applies an OpenCV filter to every image in a folder:

- **Grayscale** — straightforward grayscale conversion
- **Cartoonize** — edge detection + bilateral smoothing combined for a
  cartoon-style look

```bash
python effects.py
```
Prompts for:
1. Effect — Grayscale / Cartoonize / Both
2. Folder containing images
3. Include subfolders?
4. Overwrite in place, or write to a separate output folder?

**Example:**
```
=== Image Effects ===
Which effect do you want to apply?
  1. Grayscale
  2. Cartoonize
  3. Both
Enter choice (1/2/3): 3
Enter the folder path containing images: /home/rohit/Photos/product_shots
Include subfolders too? [y/N]: n
Overwrite images in place? (No = write copies to an output folder, originals kept) [y/N]: n
[INFO] Output will be written to: /home/rohit/Photos/product_shots_output
[INFO] Grayscale: processed 40, failed 0.
[INFO] Cartoonize: processed 40, failed 0.
```

If you pick **Both** and choose *not* to overwrite in place, grayscale and
cartoon outputs are written to two separate folders
(`..._output` and `..._output_cartoon`) so they don't clobber each other.

If overwriting in place, be sure you actually want that — there is no
undo for this one (no output-folder safety net), so it's worth doing a dry
run on a copy of your folder first if you're unsure.

---

## 5. `gallery_sort.py` (optional) — sort into an existing named Gallery (images + videos)

Use this if you already have a structure like:
```
Gallery/
├── Rishi/
│   ├── images/
│   └── videos/
├── Anu/
│   ├── images/
│   └── videos/
└── ...
```
and want new incoming photos/videos automatically matched against these
**existing named people** and dropped into their existing folders — not
auto-numbered `person_0`/`person_1` folders like `face_sort.py` creates.
Anything that doesn't match a known person goes to `Gallery/Unsorted/`
instead — this tool never invents a new named person folder on its own.

**Two separate modes, run independently:**

- **`index`** — (re)builds the face database completely from scratch by
  scanning every existing `Gallery/<Name>/images/` and `Gallery/<Name>/videos/`
  folder. Run this once before your first sort. It does **not** run
  automatically — you trigger it manually, which also makes it the recovery
  path if the database ever gets corrupted (just re-run it).
- **`sort`** — takes a folder of new files, matches faces against the
  database `index` built, copies matches into that person's existing
  folder, and sends anything unmatched to `Gallery/Unsorted/`.

**Video matching samples frames instead of every frame** (`--video_sample`):
- `middle` (default) — 1 frame from the middle of the video. Fast.
- `multi` — several frames spread across the video. Slower, but more
  likely to catch a face that's only visible part of the time.

Same heavy dependencies as `face_sort.py`/`face_cluster.py` — see
[GPU setup](#gpu-setup--read-this-if-face_sortpyface_clusterpy-arent-using-your-gpu) above.

**Interactive mode:**
```bash
python gallery_sort.py
```
Prompts you to pick Sort or (Re)index first, then walks through the
relevant options for whichever you picked.

**CLI mode** (two subcommands):
```bash
# Build the database from your existing Gallery folders (run once first)
python gallery_sort.py index --gallery_dir "D:/Gallery"

# Sort a folder of new files into it
python gallery_sort.py sort --gallery_dir "D:/Gallery" --source_dir "D:/Inbox"
```

| Flag (both subcommands) | Effect                                                      |
|--------------------------|-----------------------------------------------------------|
| `--gallery_dir`          | **Required.** The Gallery root containing `Name/images`, `Name/videos` folders |
| `--video_sample`         | `middle` (default) or `multi`                              |
| `--device`               | Force `cuda` or `cpu` (omit to auto-detect)                |

| Flag (`sort` only)   | Effect                                                          |
|-----------------------|------------------------------------------------------------------|
| `--source_dir`        | **Required.** Folder of new, unsorted photos/videos             |
| `--match_mode`        | `centroid` (default) or `per_face`                               |
| `--sim_thresh`        | Similarity threshold, 0–1 (default `0.45`)                       |
| `--per_face_cap`      | Max stored faces compared per person in `per_face` mode (default `50`) |
| `--no_predupe`        | Skip dedupe on the source folder before sorting                  |
| `--no_postdedupe`     | Skip dedupe on touched Gallery folders after sorting              |

**Example:**
```
=== Gallery Sorter (persistent, named folders, images + videos) ===
What do you want to do?
  1. Sort new files into Gallery
  2. (Re)index Gallery from scratch
Enter choice (1/2): 1
Enter the Gallery folder path (contains Name/images, Name/videos): D:/Gallery
Enter the folder of new photos/videos to sort: D:/Inbox
Video frame sampling for matching:
  1. Middle frame only (fast, default)
  2. Multiple frames (slower, more thorough)
Enter choice (1/2): 1
Matching mode:
  1. Centroid (fast, default)
  2. Per-face (slower, compares against every known face)
Enter choice (1/2): 1
Similarity threshold 0-1 (default 0.45, higher = stricter):
Run dedupe on source folder before sorting? [Y/n]: y
Run dedupe on touched Gallery folders after sorting? [Y/n]: y
[INFO] Pre-sort dedupe: 40 unique image(s), 6 unique video(s) to process. Skipped 3 duplicate(s), 0 corrupt file(s).
[INFO] 40 image(s), 6 video(s) to sort
[INFO] Using device: cuda
[INFO] Sorting done. 38 file(s) matched to known people, 8 file(s) sent to Unsorted/.
[INFO] Post-sort dedupe: checking touched folders for duplicate copies...
[INFO] Post-sort dedupe done. 1 duplicate file(s) removed.
[INFO] Done. DB at: D:/Gallery/gallery.db
```

Notes:
- If you add photos directly into a `Gallery/<Name>/` folder by hand (outside
  this tool), those files won't be reflected in matching until you run
  `index` again — `sort` never re-scans Gallery itself, only its own database.
- A photo/video with multiple recognized people gets copied into every one
  of their folders.
- `gallery.db` lives at the root of your Gallery folder.

---

## 6. `face_sort.py` (optional) — sort photos by person, persistently, with dedupe

> If you already have a named Gallery structure to sort into, use
> `gallery_sort.py` (section 5) instead — this one creates its own flat,
> auto-numbered `person_N/` folders and doesn't support videos.

This is the tool to reach for if you have a folder of photos of random
people and want them automatically sorted into one folder per person —
and want that sorting to keep working correctly as you add more photos
over time.

**What it does, in order:**
1. **Pre-sort dedupe** — scans the source folder and skips exact/near-duplicate
   images before spending any GPU time detecting faces in them.
2. **Detect + embed** every remaining image's faces.
3. **Match each face against a persistent database of known people** — not
   just faces seen in this run. A match reuses that person's existing
   `person_N/` folder; no match creates a brand-new one.
4. **Copies the image into every matching person's folder** — a group photo
   with 3 people in it gets copied into all 3 people's folders. If that
   exact image was already filed under a person in a previous run, the
   copy is skipped.
5. **Post-sort dedupe** inside each `person_N/` folder, in case two
   differently-named files ended up being the same photo.

Because matching is persistent, running this again next month on a folder
with 200 new photos will correctly drop new photos of "person_3" into the
same `person_3/` folder from months ago — it does not need to see the old
photos again to know who that is.

**Same heavy dependencies as `face_cluster.py`** (`torch`, `faiss`,
`insightface`, `onnxruntime`). See [GPU setup](#gpu-setup--read-this-if-face_sortpyface_clusterpy-arent-using-your-gpu)
above for the correct install commands — a plain `pip install torch` or
`uv add torch` gets you the CPU-only build, which will silently work but be
much slower.

GPU vs. CPU is auto-detected via `torch.cuda.is_available()`. Run
`python check_gpu.py` after installing to confirm the GPU build actually
took.

**Interactive mode:**
```bash
python face_sort.py
```
Prompts for:
1. Source folder of photos to sort
2. Output folder for `person_N/` folders + database (created if missing)
3. Matching mode — Centroid (fast, default) or Per-face (slower, more precise)
4. Similarity threshold (default `0.45`)
5. Whether to dedupe before sorting (default: **yes**)
6. Whether to dedupe after sorting (default: **yes**)

**CLI mode:**
```bash
python face_sort.py --source_dir "/path/to/photos" --people_dir ./sorted_people
```

| Flag              | Effect                                                                    |
|-------------------|-----------------------------------------------------------------------------|
| `--source_dir`    | **Required.** Folder of photos to sort                                     |
| `--people_dir`    | Where `person_N/` folders + the database go (default `./sorted_people`)    |
| `--db_name`       | SQLite filename (default `people.db`)                                      |
| `--match_mode`    | `centroid` (default, fast) or `per_face` (slower, more precise)            |
| `--sim_thresh`    | Similarity threshold, 0–1 (default `0.45`) — lower = looser matches        |
| `--per_face_cap`  | Max stored faces compared per person in `per_face` mode (default `50`)     |
| `--device`        | Force `cuda` or `cpu` (omit to auto-detect)                                |
| `--no_predupe`    | Skip the pre-sort dedupe pass                                              |
| `--no_postdedupe` | Skip the post-sort dedupe pass                                             |

**Centroid vs. per-face matching:**
- **Centroid** (default) keeps one running-average embedding per person.
  Comparing a new face means one comparison per *known person* — fast, and
  scales well as your library grows. Good default for most collections.
- **Per-face** compares a new face against that person's individually
  stored face embeddings (most recent `--per_face_cap`, default 50) and
  takes the best match. More accurate for people whose photos vary a lot
  (different angles, lighting, glasses, age) at the cost of being slower
  as more faces accumulate per person.

**What gets created in `people_dir`:**
```
sorted_people/
├── people.db          # SQLite: people, faces, embeddings, image records
├── person_0/           # all photos containing this person
├── person_1/
├── person_2/
└── ...
```

**Example:**
```
=== Face-Based Photo Sorter (persistent identities, GPU-accelerated) ===
Enter the folder path containing photos to sort: /home/rohit/Photos/inbox
Enter the folder where sorted person_N folders + database should live (created if missing): /home/rohit/Photos/sorted
Matching mode:
  1. Centroid (fast, default)
  2. Per-face (slower, compares against every known face)
Enter choice (1/2): 1
Similarity threshold 0-1 (default 0.45, higher = stricter):
Run dedupe on source folder before sorting? [Y/n]: y
Run dedupe within each person folder after sorting? [Y/n]: y
[INFO] Pre-sort dedupe: 240 unique image(s) will be processed, 8 duplicate(s) skipped (won't waste GPU time), 1 corrupt file(s) skipped.
[INFO] 240 image(s) to process
[INFO] Using device: cuda
[INFO] New person: person_0 (best existing sim was -1.000)
[INFO] New person: person_1 (best existing sim was 0.180)
...
[INFO] Sorting done. 6 new person folder(s) created, 312 face(s) matched to existing people, 4 image(s) had no detectable face.
[INFO] Post-sort dedupe: checking each person folder for duplicate copies...
[INFO] Post-sort dedupe done. 2 duplicate file(s) removed.
[INFO] Done. DB at: /home/rohit/Photos/sorted/people.db, sorted photos under: /home/rohit/Photos/sorted
```

Run it again later on a folder with new photos added, pointed at the same
`--people_dir`, and it picks up right where it left off — same people,
same folders, no re-clustering from scratch.

Notes:
- Original source photos are **never modified or moved** — only read and
  copied.
- Raise `--sim_thresh` if two different people are getting merged into one
  folder; lower it if the same person is ending up in multiple `person_N/`
  folders.
- The pre-sort dedupe check is separate from the post-sort one: pre-sort
  looks at your *source* folder before any sorting happens; post-sort looks
  *inside each person's folder* after copying, since two differently-named
  files could still be the same photo once grouped together.

---

## 7. `face_cluster.py` (optional, legacy) — one-shot face detection & clustering

> **This is superseded by `face_sort.py` (section 5) for most use cases.**
> It's kept because it still has value as a one-off: query a batch of
> photos, dump a DB + cluster export, and discard it — nothing persists
> between runs. If you want identities that build up over time and stay
> stable as you add more photos, use `face_sort.py` instead.

Scans a folder of photos, detects every face (RetinaFace via InsightFace),
computes a face embedding for each (ArcFace), stores everything in a local
SQLite database, then clusters faces into "probably the same person" groups
using FAISS similarity search **within that single run only** — cluster
numbers aren't stable across runs, and running it again on an updated
folder starts clustering over from scratch. Optionally, it also copies the
full original photos into per-cluster folders.

**This is heavier than the rest of the toolkit.** It needs `torch`, `faiss`,
`insightface`, and `onnxruntime` (GPU build recommended) — the base install
does *not* include these. See [GPU setup](#gpu-setup--read-this-if-face_sortpyface_clusterpy-arent-using-your-gpu)
above for the correct install commands.

GPU vs. CPU is **auto-detected** — it uses CUDA automatically if available
(via `torch.cuda.is_available()`), otherwise falls back to CPU. No flag needed.

If these dependencies aren't installed, `main.py`'s menu option 5 will tell
you so (and point back here) instead of crashing — the rest of the toolkit
works completely independently of this module.

**Interactive mode:**
```bash
python face_cluster.py
```
Prompts for:
1. Folder path containing photos
2. Output folder for the database/thumbnails/crops (created if missing)
3. Whether to export full original images into per-cluster folders (default: **yes**)

**CLI mode:**
```bash
python face_cluster.py --photos_dir "/path/to/photos" --output_dir ./photo_db --export_clusters
```

| Flag              | Effect                                                                 |
|-------------------|--------------------------------------------------------------------------|
| `--photos_dir`    | **Required.** Folder to scan                                            |
| `--output_dir`    | Where the DB, thumbnails, and face crops go (default `./photo_db`)      |
| `--db_name`       | SQLite filename (default `photos.db`)                                    |
| `--device`        | Force `cuda` or `cpu` (omit to auto-detect)                              |
| `--sim_thresh`    | Similarity threshold for clustering, 0–1 (default `0.4`) — lower = looser matches |
| `--top_k`         | How many nearest neighbors FAISS checks per face (default `20`)          |
| `--export_clusters` | Also copy full original photos into `output_dir/clusters/person_N/`    |

**What gets created in `output_dir`:**
```
photo_db/
├── photos.db            # SQLite: images, faces, embeddings, cluster IDs
├── thumbnails/           # small JPEG thumbnails, one per photo
├── crops/                # cropped face images, one per detected face
└── clusters/              # only if --export_clusters is used
    ├── person_0/          # all photos containing this person
    ├── person_1/
    ├── unclustered/        # faces that didn't match any group
    └── clusters.json       # cluster_id -> list of exported file paths
```

**Example:**
```
=== Face Detection & Clustering (GPU-accelerated, optional module) ===
Enter the folder path containing photos: /home/rohit/Photos/2024
Enter the output folder for the DB/thumbnails/crops (created if missing): /home/rohit/Photos/2024_faces
Export full original images into per-cluster folders too? [Y/n]: y
[INFO] Using device: cuda
Found 512 images
Images: 100%|████████████████| 512/512 [01:42<00:00]
[INFO] Total faces: 634
[INFO] Clustering summary: {-1: 12, 0: 88, 1: 47, 2: 203, ...}
[INFO] Exported clusters to /home/rohit/Photos/2024_faces/clusters (clusters.json included)
[INFO] Done. DB at: /home/rohit/Photos/2024_faces/photos.db
```

Notes:
- Original photos are **never modified or moved** — the pipeline only reads
  them, copies (if exporting), and writes to `output_dir`.
- Re-running on the same folder skips re-generating thumbnails that already
  exist (matched by file hash), but will re-detect faces each run.
- Cluster `-1` (or `unclustered/` folder) means a face didn't match closely
  enough with any other face to be grouped — expect a handful of these on
  most real photo collections.
- Lower `--sim_thresh` if you're getting too many separate clusters for the
  same person; raise it if different people are getting merged into one
  cluster.

---

## Design notes / why it's structured this way

- **`utils.py`** centralizes path prompting, extension lists, and logging so
  every script behaves consistently (same prompts, same validation, same
  log format) instead of each having its own copy-pasted logic.
- **`effects.py`** merges what used to be two separate one-off scripts
  (grayscale-only, cartoon-only) because they're the same category of
  operation — "run a per-image OpenCV filter over a folder" — just with a
  different filter function plugged in.
- **`dedupe.py`**, **`rename.py`**, and **`separate_media.py`** stay separate
  since they solve distinct problems (identifying duplicates vs. renaming
  vs. sorting by type) and you're likely to use them independently, in
  different orders, depending on the job.
- Destructive actions (overwrite-in-place effects, renaming, moving in
  `separate_media`) always show you what will happen and/or default to the
  safer option (`copy` over `move`, output-folder over in-place) unless you
  explicitly opt into the riskier one.
- **`face_sort.py`** and **`face_cluster.py`** stay fully isolated: their
  heavy dependencies (`torch`, `faiss`, `insightface`) are imported lazily,
  only when the module actually runs, so the rest of the toolkit never
  requires them and keeps working even if you never touch face features.
- **`face_sort.py` reuses `face_cluster.py`'s detection engine and
  `dedupe.py`'s hashing/duplicate logic directly** instead of duplicating
  either — it only adds the persistent-identity database and the
  copy-into-folders/dedupe-around-it workflow on top.

## Suggested workflow

For a messy folder of mixed photos/videos/junk:

```bash
python main.py
# 1. Separate media by type       -> Images/ Videos/ Others/
# 2. Remove duplicates            -> dedupe Images/ into Images_unique/
# 3. Bulk rename                  -> rename Images_unique/ to a clean sequence
# 4. Apply image effects          -> grayscale/cartoonize if needed
```

For sorting a folder of random people's photos into per-person folders:

```bash
python main.py
# 5. Sort photos by person -> pick source folder + a people_dir to build up over time
#    Run it again any time you add new photos to the source folder — it
#    reuses the same person_N/ folders instead of starting over.
```