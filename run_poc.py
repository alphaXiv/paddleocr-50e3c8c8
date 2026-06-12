#!/usr/bin/env python3
"""Minimal proof-of-concept for PaddleOCR-VL-1.6 (arXiv 2606.03264).

Runs the full released v1.6 pipeline (PP-DocLayoutV3 layout analysis + the
compact 0.9B VLM recognizer) on several document images and writes the
structured Markdown/JSON parse to .openresearch/artifacts/. Illustrates the
paper's core claim: a 0.9B document VLM produces high-fidelity structured
parses of text, tables and formulas.

Images:
  - demo_page : multilingual (Chinese) newspaper page (text + figure + reading order)
  - demo_paper: research-paper page (English text + formulas + table)
  - table     : an explicit table image (table structure -> HTML/Markdown)
  - multipage : a small multi-page PDF, used to exercise the v1.6
                ``restructure_pages`` / ``concatenate_markdown_pages`` path
                that the single-image demos never touch

Hardened: explicit GPU device, startup device diagnostics, non-fatal image
fetch, and a hard per-image wall-clock guard so the run can never hang silently.
"""
import os
import re
import sys
import time
import signal
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(ROOT, ".openresearch", "artifacts")
IMG_DIR = os.path.join(ROOT, "demo_images")
os.makedirs(ART, exist_ok=True)
os.makedirs(IMG_DIR, exist_ok=True)

IMAGES = {
    "demo_page": "https://paddle-model-ecology.bj.bcebos.com/paddlex/imgs/demo_image/paddleocr_vl_demo.png",
    "demo_paper": "https://paddle-model-ecology.bj.bcebos.com/paddlex/imgs/demo_image/demo_paper.png",
    "table": "https://paddle-model-ecology.bj.bcebos.com/paddlex/imgs/demo_image/table_recognition.jpg",
    # Multi-page PDF: drives PaddleOCR-VL's per-page predict + restructure_pages
    # path (cross-page table merging, multi-level title relevel, and full
    # Markdown concatenation) which the three single-page rasters never reach.
    "multipage": "https://paddle-model-ecology.bj.bcebos.com/paddlex/imgs/demo_image/vehicle_certificate-1.pdf",
}

PER_IMAGE_TIMEOUT = 900  # seconds; guard against a silent hang


class Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise Timeout()


def fetch(name, url):
    path = os.path.join(IMG_DIR, name + os.path.splitext(url)[1])
    if not os.path.exists(path):
        print(f"Downloading {name} <- {url}", flush=True)
        try:
            urllib.request.urlretrieve(url, path)
        except Exception as e:
            print(f"  fetch failed for {name}: {e}", flush=True)
            return None
    return path


def device_diagnostics():
    import paddle
    print("=== Paddle device diagnostics ===", flush=True)
    print("paddle.__version__:", paddle.__version__, flush=True)
    print("is_compiled_with_cuda:", paddle.is_compiled_with_cuda(), flush=True)
    try:
        print("device_count:", paddle.device.cuda.device_count(), flush=True)
    except Exception as e:
        print("device_count error:", e, flush=True)
    print("get_device:", paddle.device.get_device(), flush=True)
    try:
        paddle.set_device("gpu:0")
        a = paddle.randn([2048, 2048])
        b = paddle.randn([2048, 2048])
        paddle.device.cuda.synchronize()
        t0 = time.time()
        for _ in range(20):
            paddle.matmul(a, b)
        paddle.device.cuda.synchronize()
        dt = time.time() - t0
        print(f"GPU matmul 20x2048^3 in {dt:.3f}s -> GPU OK", flush=True)
    except Exception as e:
        print("GPU matmul failed:", e, flush=True)


def content_flags(md):
    """Detect table / formula / heading markers in parsed markdown."""
    has_table = bool(re.search(r"<table|</td>|\|\s*-{2,}\s*\|", md)) or md.count("|") > 8
    has_formula = bool(re.search(r"\$\$|\\frac|\\sum|\\int|\\begin\{|\\alpha|\\theta|\$.+\$", md))
    has_heading = bool(re.search(r"^#{1,6}\s", md, re.M))
    return has_table, has_formula, has_heading


def main():
    device_diagnostics()

    from paddleocr import PaddleOCRVL
    print("\nConstructing PaddleOCR-VL v1.6 pipeline on gpu...", flush=True)
    t0 = time.time()
    pipeline = PaddleOCRVL(pipeline_version="v1.6", device="gpu:0")
    print(f"Pipeline ready in {time.time()-t0:.1f}s", flush=True)

    summary = []
    for name, url in IMAGES.items():
        img = fetch(name, url)
        if img is None:
            continue
        print(f"\n=== Predicting on {name} ({img}) ===", flush=True)
        signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(PER_IMAGE_TIMEOUT)
        t0 = time.time()
        try:
            outputs = list(pipeline.predict(img))
        except Timeout:
            print(f"!! TIMEOUT after {PER_IMAGE_TIMEOUT}s on {name}", flush=True)
            summary.append({"image": name, "seconds": PER_IMAGE_TIMEOUT,
                            "pages": 0,
                            "blocks": -1, "chars": 0, "table": False,
                            "formula": False, "heading": False})
            continue
        finally:
            signal.alarm(0)
        dt = time.time() - t0
        print(f"Inference on {name}: {dt:.1f}s, {len(outputs)} result block(s)",
              flush=True)

        md_all = ""
        for i, res in enumerate(outputs):
            stem = f"{name}_{i}"
            try:
                res.save_to_markdown(save_path=ART)
            except Exception as e:
                print(f"  save_to_markdown failed: {e}", flush=True)
            try:
                res.save_to_json(save_path=ART)
            except Exception as e:
                print(f"  save_to_json failed: {e}", flush=True)
            md = getattr(res, "markdown", None)
            if isinstance(md, dict):
                md = md.get("markdown_texts") or md.get("text") or str(md)
            if md:
                md_all += str(md)
                print(f"\n----- {stem} parsed markdown (first 1800 chars) -----",
                      flush=True)
                print(str(md)[:1800], flush=True)
        has_t, has_f, has_h = content_flags(md_all)
        print(f"\n[{name}] content flags: table={has_t} formula={has_f} "
              f"heading={has_h}", flush=True)

        # Exercise the v1.6 multi-page restructure path: cross-page table
        # merging + concatenation of every page's Markdown into a single doc.
        # For single-page inputs this is effectively a no-op but still
        # validates the wrapper plumbing; for the multi-page PDF it is the
        # whole point of the demo.
        full_md = ""
        try:
            restructured = pipeline.restructure_pages(
                outputs, merge_tables=True, concatenate_pages=True
            )
            for res in restructured:
                md = getattr(res, "markdown", None)
                if isinstance(md, dict):
                    md = md.get("markdown_texts") or md.get("text") or ""
                if md:
                    full_md += str(md)
            full_path = os.path.join(ART, f"{name}_full.md")
            with open(full_path, "w") as fh:
                fh.write(full_md)
            print(f"  wrote concatenated markdown -> {full_path} "
                  f"({len(full_md)} chars)", flush=True)
        except Exception as e:
            print(f"  restructure_pages failed for {name}: {e}", flush=True)

        summary.append({"image": name, "seconds": round(dt, 1),
                        "pages": len(outputs),
                        "blocks": len(outputs), "chars": len(md_all),
                        "table": has_t, "formula": has_f, "heading": has_h})

    files = sorted(os.listdir(ART))
    print("\n=== Artifacts produced ===", flush=True)
    for f in files:
        p = os.path.join(ART, f)
        if os.path.isfile(p):
            print(f"  {f}  ({os.path.getsize(p)} bytes)", flush=True)

    eval_path = os.path.join(ART, "EVAL.md")
    with open(eval_path, "w") as f:
        f.write("# PaddleOCR-VL-1.6 minimal repro — EVAL\n\n")
        f.write("Full v1.6 pipeline (PP-DocLayoutV3 + compact 0.9B VLM) on "
                "document images, run on a single A40 GPU.\n\n")
        f.write("| image | seconds | pages | blocks | md chars | table | formula | heading |\n")
        f.write("|---|---|---|---|---|---|---|---|\n")
        for s in summary:
            f.write(f"| {s['image']} | {s['seconds']} | {s['pages']} | "
                    f"{s['blocks']} | {s['chars']} | {s['table']} | "
                    f"{s['formula']} | {s['heading']} |\n")
        f.write("\nArtifacts: " + ", ".join(files) + "\n")
    print(f"\nWrote {eval_path}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
