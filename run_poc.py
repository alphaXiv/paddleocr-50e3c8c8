#!/usr/bin/env python3
"""Minimal proof-of-concept for PaddleOCR-VL-1.6 (arXiv 2606.03264).

Runs the full released v1.6 pipeline (layout analysis + the compact 0.9B VLM
recognizer) on a few document images and writes the structured Markdown/JSON
parse to .openresearch/artifacts/. This illustrates the paper's core claim:
a 0.9B document VLM produces high-fidelity structured parses of text, tables
and formulas.
"""
import os
import sys
import time
import json
import urllib.request

ART = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   ".openresearch", "artifacts")
os.makedirs(ART, exist_ok=True)

# Representative document images covering text/layout, a table, and a formula.
IMAGES = {
    "demo_page": "https://paddle-model-ecology.bj.bcebos.com/paddlex/imgs/demo_image/paddleocr_vl_demo.png",
}

IMG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo_images")
os.makedirs(IMG_DIR, exist_ok=True)


def fetch(name, url):
    path = os.path.join(IMG_DIR, name + os.path.splitext(url)[1])
    if not os.path.exists(path):
        print(f"Downloading {name} <- {url}", flush=True)
        urllib.request.urlretrieve(url, path)
    return path


def main():
    from paddleocr import PaddleOCRVL

    print("Constructing PaddleOCR-VL v1.6 pipeline...", flush=True)
    t0 = time.time()
    pipeline = PaddleOCRVL(pipeline_version="v1.6")
    print(f"Pipeline ready in {time.time()-t0:.1f}s", flush=True)

    summary = []
    for name, url in IMAGES.items():
        img = fetch(name, url)
        print(f"\n=== Predicting on {name} ({img}) ===", flush=True)
        t0 = time.time()
        outputs = list(pipeline.predict(img))
        dt = time.time() - t0
        print(f"Inference on {name}: {dt:.1f}s, {len(outputs)} result block(s)",
              flush=True)

        md_chars = 0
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
            # Try to capture the markdown text for the summary/log.
            md = None
            for attr in ("markdown",):
                md = getattr(res, attr, None)
                if md is not None:
                    break
            if isinstance(md, dict):
                md = md.get("markdown_texts") or md.get("text") or str(md)
            if md:
                md_chars += len(str(md))
                print(f"\n----- {stem} parsed markdown (first 1500 chars) -----",
                      flush=True)
                print(str(md)[:1500], flush=True)
        summary.append({"image": name, "seconds": round(dt, 1),
                        "blocks": len(outputs), "markdown_chars": md_chars})

    # List artifact files produced.
    files = sorted(os.listdir(ART))
    print("\n=== Artifacts produced ===", flush=True)
    for f in files:
        p = os.path.join(ART, f)
        print(f"  {f}  ({os.path.getsize(p)} bytes)", flush=True)

    # EVAL.md
    eval_path = os.path.join(ART, "EVAL.md")
    with open(eval_path, "w") as f:
        f.write("# PaddleOCR-VL-1.6 minimal repro — EVAL\n\n")
        f.write("Full v1.6 pipeline (layout analysis + 0.9B VLM) run on "
                "document images.\n\n")
        f.write("| image | seconds | blocks | markdown chars |\n")
        f.write("|---|---|---|---|\n")
        for s in summary:
            f.write(f"| {s['image']} | {s['seconds']} | {s['blocks']} | "
                    f"{s['markdown_chars']} |\n")
        f.write("\nArtifacts: " + ", ".join(files) + "\n")
    print(f"\nWrote {eval_path}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
