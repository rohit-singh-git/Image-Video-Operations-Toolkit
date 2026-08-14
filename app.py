"""
app.py — Streamlit UI for the Image/Video Operations Toolkit.

One tab per script, mirroring the tabbed layout of tools like AUTOMATIC1111's
Stable Diffusion UI. Each tab is a thin wrapper around the same functions the
CLI scripts call directly — no logic is duplicated here, this file only
collects inputs, calls the existing backend functions, and displays results.

Run with:
    streamlit run app.py
"""

import contextlib
import io
import logging
import sys
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Image/Video Operations Toolkit", layout="wide")


# ---------------------------------------------------------------------------
# Shared log capture — every backend module logs via utils.setup_logging(),
# which propagates to the root logger by default. Attaching one handler here
# catches output from ALL of them without touching any existing file.
# ---------------------------------------------------------------------------
class ListHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(self.format(record))

    def drain(self):
        text = "\n".join(self.records)
        self.records = []
        return text


@st.cache_resource
def get_log_handler():
    handler = ListHandler()
    handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    root = logging.getLogger()
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    return handler


log_handler = get_log_handler()


@contextlib.contextmanager
def captured_output():
    """Captures both stdout/print() output and logging output during a block."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        yield
    stdout_text = buf.getvalue()
    log_text = log_handler.drain()
    combined = "\n".join(t for t in [stdout_text.strip(), log_text.strip()] if t)
    if combined:
        st.code(combined, language=None)


def missing_deps_error(e: ImportError):
    st.error(
        f"Face-related dependencies aren't installed ({e}). "
        "See README.md's GPU setup section — install with `uv sync --extra faces` "
        "or the equivalent pip commands."
    )


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_names = [
    "🖥️ Check GPU",
    "📂 Separate Media",
    "🗑️ Dedupe",
    "✏️ Rename",
    "🎨 Effects",
    "🖼️ Gallery: Index",
    "📤 Gallery: Sort",
    "🧑 Face Sort",
    "🕸️ Face Cluster (legacy)",
]
tabs = st.tabs(tab_names)


# --- Check GPU --------------------------------------------------------------
with tabs[0]:
    st.header("GPU Diagnostics")
    st.caption(
        "Checks nvidia-smi, torch CUDA support, and onnxruntime's CUDA provider — including whether it actually loads, not just whether it's installed."
    )
    if st.button("Run diagnostics", key="run_gpu_check"):
        import check_gpu

        with st.spinner("Running checks..."):
            with captured_output():
                check_gpu.check_nvidia_driver()
                check_gpu.check_torch()
                check_gpu.check_onnxruntime()


# --- Separate Media ----------------------------------------------------------
with tabs[1]:
    st.header("Separate Media by Type")
    st.caption("Sorts a folder's files into Images/ Videos/ (Others/) subfolders.")
    folder = st.text_input("Folder path", key="sep_folder")
    col1, col2, col3 = st.columns(3)
    recursive = col1.checkbox("Include subfolders", key="sep_recursive")
    copy_files = col2.checkbox("Copy instead of move", key="sep_copy")
    move_others = col3.checkbox(
        "Also sort unrecognized types into Others/", key="sep_others"
    )

    if st.button("Run", key="run_separate"):
        if not folder.strip():
            st.warning("Enter a folder path first.")
        else:
            import separate_media

            with st.spinner("Sorting..."):
                with captured_output():
                    separate_media.separate_media(
                        folder,
                        recursive=recursive,
                        copy_files=copy_files,
                        move_others=move_others,
                    )


# --- Dedupe -------------------------------------------------------------------
with tabs[2]:
    st.header("Remove Duplicates")
    st.caption(
        "Perceptual-hash dedupe for images and/or videos. Keeps the larger file when a duplicate is found; originals are never modified, unique files are copied to the output folder."
    )
    source = st.text_input("Folder to scan", key="dedupe_source")
    output = st.text_input("Output folder for unique files", key="dedupe_output")
    what = st.radio(
        "What to dedupe",
        ["Images", "Videos", "Both"],
        horizontal=True,
        key="dedupe_what",
    )

    if st.button("Run", key="run_dedupe"):
        if not source.strip() or not output.strip():
            st.warning("Enter both a source and output folder.")
        else:
            import dedupe
            from utils import IMAGE_EXTS, VIDEO_EXTS, ensure_dir

            ensure_dir(Path(output))
            with st.spinner("Scanning for duplicates..."):
                with captured_output():
                    if what in ("Images", "Both"):
                        dedupe.process(
                            source,
                            output,
                            IMAGE_EXTS,
                            dedupe.hash_image,
                            "Image de-duplication",
                        )
                    if what in ("Videos", "Both"):
                        dedupe.process(
                            source,
                            output,
                            VIDEO_EXTS,
                            dedupe.hash_video,
                            "Video de-duplication",
                        )


# --- Rename ---------------------------------------------------------------
with tabs[3]:
    st.header("Bulk Rename")
    st.caption(
        "Renames every file directly in a folder to <prefix><n><ext>. Writes a rename_log.csv you can use to reverse it."
    )
    rn_folder = st.text_input("Folder path", key="rename_folder")
    col1, col2 = st.columns(2)
    prefix = col1.text_input("Prefix (optional)", key="rename_prefix")
    start = col2.number_input(
        "Start numbering at", min_value=0, value=0, step=1, key="rename_start"
    )

    if rn_folder.strip() and Path(rn_folder).expanduser().is_dir():
        import rename as rename_mod

        files = rename_mod.list_files(Path(rn_folder).expanduser())
        if files:
            st.write(f"**{len(files)} file(s) found.** Preview:")
            for old_name, new_name in rename_mod.preview_rename(
                files, prefix, int(start)
            ):
                st.text(f"{old_name}  ->  {new_name}")
            if len(files) > 5:
                st.caption(f"...and {len(files) - 5} more")

            if st.button("Rename files", key="run_rename"):
                with st.spinner("Renaming..."):
                    with captured_output():
                        renamed, total, log_path, skipped = rename_mod.do_rename(
                            Path(rn_folder).expanduser(), prefix, int(start)
                        )
                st.success(f"Renamed {renamed}/{total} file(s).")
                if skipped:
                    st.warning(
                        f"Skipped {len(skipped)} file(s) due to name conflicts — see log above."
                    )
        else:
            st.info("No files found in that folder.")


# --- Effects ----------------------------------------------------------------
with tabs[4]:
    st.header("Image Effects")
    st.caption("Grayscale and/or cartoonize every image in a folder.")
    fx_folder = st.text_input("Folder path", key="fx_folder")
    effect_choice = st.radio(
        "Effect", ["Grayscale", "Cartoonize", "Both"], horizontal=True, key="fx_effect"
    )
    col1, col2 = st.columns(2)
    fx_recursive = col1.checkbox("Include subfolders", key="fx_recursive")
    fx_in_place = col2.checkbox(
        "Overwrite in place (unchecked = write to a new output folder)",
        key="fx_in_place",
    )

    if st.button("Run", key="run_effects"):
        if not fx_folder.strip():
            st.warning("Enter a folder path first.")
        else:
            import effects
            from utils import ensure_dir

            root = Path(fx_folder).expanduser()
            output_root = None
            if not fx_in_place:
                output_root = root.parent / f"{root.name}_output"
                ensure_dir(output_root)

            with st.spinner("Applying effect(s)..."):
                with captured_output():
                    if effect_choice in ("Grayscale", "Both"):
                        effects.process_folder(
                            root,
                            fx_recursive,
                            effects.to_grayscale,
                            fx_in_place,
                            output_root if not fx_in_place else None,
                            "Grayscale",
                        )
                    if effect_choice in ("Cartoonize", "Both"):
                        cartoon_output = output_root
                        if effect_choice == "Both" and output_root is not None:
                            cartoon_output = (
                                output_root.parent / f"{output_root.name}_cartoon"
                            )
                            ensure_dir(cartoon_output)
                        effects.process_folder(
                            root,
                            fx_recursive,
                            effects.to_cartoon,
                            fx_in_place,
                            cartoon_output if not fx_in_place else None,
                            "Cartoonize",
                        )
            if output_root is not None:
                st.success(f"Output written to: {output_root}")


# --- Gallery: Index -----------------------------------------------------------
with tabs[5]:
    st.header("Gallery: (Re)build Index")
    st.caption(
        "Rebuilds the face database from scratch by scanning every existing Gallery/<Name>/images and videos folder. Run this once before your first sort, or any time you edit Gallery folders by hand."
    )
    gi_gallery = st.text_input("Gallery folder path", key="gidx_gallery")
    col1, col2, col3 = st.columns(3)
    gi_video_sample = col1.selectbox(
        "Video frame sampling", ["middle", "multi"], key="gidx_video_sample"
    )
    gi_det_thresh = col2.slider(
        "Detection confidence threshold", 0.0, 1.0, 0.5, 0.05, key="gidx_det_thresh"
    )
    gi_min_face = col3.number_input(
        "Min face size (px)", min_value=8, value=40, step=4, key="gidx_min_face"
    )
    gi_device = st.selectbox("Device", ["auto", "cuda", "cpu"], key="gidx_device")

    if st.button("Rebuild index", key="run_gallery_index"):
        if not gi_gallery.strip():
            st.warning("Enter the Gallery folder path first.")
        else:
            import gallery_sort

            device = None if gi_device == "auto" else gi_device
            with st.spinner(
                "Indexing Gallery — this re-scans every photo/video in every person folder..."
            ):
                try:
                    with captured_output():
                        gallery_sort.index_gallery(
                            gi_gallery,
                            video_sample=gi_video_sample,
                            device=device,
                            det_thresh=gi_det_thresh,
                            min_face_size=int(gi_min_face),
                        )
                except ImportError as e:
                    missing_deps_error(e)
                else:
                    st.success("Indexing complete.")


# --- Gallery: Sort --------------------------------------------------------------
with tabs[6]:
    st.header("Gallery: Sort New Files")
    st.caption(
        "Matches new files against people already known to the Gallery database. Matches go into that person's existing folder; unmatched files go to Gallery/Unsorted/."
    )
    gs_source = st.text_input("Folder of new photos/videos", key="gsort_source")
    gs_gallery = st.text_input("Gallery folder path", key="gsort_gallery")

    col1, col2 = st.columns(2)
    gs_video_sample = col1.selectbox(
        "Video frame sampling", ["middle", "multi"], key="gsort_video_sample"
    )
    gs_match_mode = col2.selectbox(
        "Matching mode", ["centroid", "per_face"], key="gsort_match_mode"
    )

    col3, col4 = st.columns(2)
    gs_sim_thresh = col3.slider(
        "Similarity threshold", 0.0, 1.0, 0.45, 0.01, key="gsort_sim_thresh"
    )
    gs_margin = col4.slider(
        "Match margin (ambiguity rejection)", 0.0, 0.3, 0.08, 0.01, key="gsort_margin"
    )

    col5, col6, col7 = st.columns(3)
    gs_det_thresh = col5.slider(
        "Detection confidence threshold", 0.0, 1.0, 0.5, 0.05, key="gsort_det_thresh"
    )
    gs_min_face = col6.number_input(
        "Min face size (px)", min_value=8, value=40, step=4, key="gsort_min_face"
    )
    gs_device = col7.selectbox("Device", ["auto", "cuda", "cpu"], key="gsort_device")

    col8, col9 = st.columns(2)
    gs_predupe = col8.checkbox(
        "Dedupe source folder before sorting", value=True, key="gsort_predupe"
    )
    gs_postdedupe = col9.checkbox(
        "Dedupe touched Gallery folders after sorting",
        value=True,
        key="gsort_postdedupe",
    )

    if st.button("Sort files", key="run_gallery_sort"):
        if not gs_source.strip() or not gs_gallery.strip():
            st.warning("Enter both a source folder and the Gallery folder path.")
        else:
            import gallery_sort

            device = None if gs_device == "auto" else gs_device
            with st.spinner("Sorting..."):
                try:
                    with captured_output():
                        gallery_sort.run_sort(
                            gs_source,
                            gs_gallery,
                            video_sample=gs_video_sample,
                            match_mode=gs_match_mode,
                            sim_thresh=gs_sim_thresh,
                            margin=gs_margin,
                            device=device,
                            det_thresh=gs_det_thresh,
                            min_face_size=int(gs_min_face),
                            do_predupe=gs_predupe,
                            do_postdedupe=gs_postdedupe,
                        )
                except ImportError as e:
                    missing_deps_error(e)
                else:
                    st.success("Sorting complete.")


# --- Face Sort (auto-numbered) -----------------------------------------------
with tabs[7]:
    st.header("Face Sort — Auto-Numbered Folders")
    st.caption(
        "Sorts photos into persistent person_0/, person_1/... folders that it creates and remembers itself. Use Gallery Sort instead if you already have named person folders."
    )
    fs_source = st.text_input("Source folder of photos", key="fsort_source")
    fs_people_dir = st.text_input(
        "Output folder for person_N/ + database", key="fsort_people_dir"
    )

    col1, col2 = st.columns(2)
    fs_match_mode = col1.selectbox(
        "Matching mode", ["centroid", "per_face"], key="fsort_match_mode"
    )
    fs_sim_thresh = col2.slider(
        "Similarity threshold", 0.0, 1.0, 0.45, 0.01, key="fsort_sim_thresh"
    )

    col3, col4 = st.columns(2)
    fs_margin = col3.slider(
        "Match margin (ambiguity rejection)", 0.0, 0.3, 0.08, 0.01, key="fsort_margin"
    )
    fs_device = col4.selectbox("Device", ["auto", "cuda", "cpu"], key="fsort_device")

    col5, col6 = st.columns(2)
    fs_det_thresh = col5.slider(
        "Detection confidence threshold", 0.0, 1.0, 0.5, 0.05, key="fsort_det_thresh"
    )
    fs_min_face = col6.number_input(
        "Min face size (px)", min_value=8, value=40, step=4, key="fsort_min_face"
    )

    col7, col8 = st.columns(2)
    fs_predupe = col7.checkbox(
        "Dedupe source folder before sorting", value=True, key="fsort_predupe"
    )
    fs_postdedupe = col8.checkbox(
        "Dedupe each person folder after sorting", value=True, key="fsort_postdedupe"
    )

    if st.button("Sort files", key="run_face_sort"):
        if not fs_source.strip() or not fs_people_dir.strip():
            st.warning("Enter both a source folder and an output folder.")
        else:
            import face_sort

            device = None if fs_device == "auto" else fs_device
            with st.spinner("Sorting..."):
                try:
                    with captured_output():
                        face_sort.run_pipeline(
                            fs_source,
                            fs_people_dir,
                            match_mode=fs_match_mode,
                            sim_thresh=fs_sim_thresh,
                            margin=fs_margin,
                            device=device,
                            det_thresh=fs_det_thresh,
                            min_face_size=int(fs_min_face),
                            do_predupe=fs_predupe,
                            do_postdedupe=fs_postdedupe,
                        )
                except ImportError as e:
                    missing_deps_error(e)
                else:
                    st.success("Sorting complete.")


# --- Face Cluster (legacy) --------------------------------------------------
with tabs[8]:
    st.header("Face Cluster — Legacy One-Shot")
    st.caption(
        "Clusters faces within a single run only — no memory between runs. Useful for a one-off batch, not for an ongoing library. Prefer Gallery Sort or Face Sort for anything persistent."
    )
    fc_photos_dir = st.text_input("Photos folder", key="fclus_photos_dir")
    fc_output_dir = st.text_input(
        "Output folder", value="./photo_db", key="fclus_output_dir"
    )

    col1, col2 = st.columns(2)
    fc_sim_thresh = col1.slider(
        "Clustering similarity threshold", 0.0, 1.0, 0.4, 0.01, key="fclus_sim_thresh"
    )
    fc_top_k = col2.number_input(
        "FAISS neighbors to search (top_k)",
        min_value=1,
        value=20,
        step=1,
        key="fclus_top_k",
    )

    fc_device = st.selectbox("Device", ["auto", "cuda", "cpu"], key="fclus_device")
    fc_export = st.checkbox(
        "Export full images into per-cluster folders", value=True, key="fclus_export"
    )

    if st.button("Run clustering", key="run_face_cluster"):
        if not fc_photos_dir.strip():
            st.warning("Enter a photos folder first.")
        else:
            import face_cluster

            device = None if fc_device == "auto" else fc_device
            with st.spinner("Detecting and clustering faces..."):
                try:
                    with captured_output():
                        face_cluster._lazy_imports()
                        face_cluster.process_images(
                            Path(fc_photos_dir),
                            Path(fc_output_dir),
                            device=device,
                            sim_thresh=fc_sim_thresh,
                            top_k=int(fc_top_k),
                            export_clusters=fc_export,
                        )
                except ImportError as e:
                    missing_deps_error(e)
                else:
                    st.success("Clustering complete.")
