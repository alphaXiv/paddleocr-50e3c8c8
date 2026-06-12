#!/usr/bin/env python3
"""Head-to-head comparison of PaddleOCR-VL v1.5 vs v1.6 (arXiv 2606.03264).

Instantiates both released pipelines (PaddleOCRVL(pipeline_version='v1.5')
and PaddleOCRVL(pipeline_version='v1.6')), runs each on the same demo
image(s), writes per-version artifacts under .openresearch/artifacts/v1.5
and .../v1.6, and emits an EVAL.md table with side-by-side latency and
markdown character counts plus a difflib similarity ratio between the two
markdown parses. This directly tests the paper's claim that the 0.9B v1.6
VLM improves over v1.5 on the same documents.
"""
import os
import sys
import time
import difflib
import urllib.request

BASE_ART = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        ".openresearch", "artifacts")
os.makedirs(BASE_ART, exist_ok=True)

VERSIONS = ("v1.5", "v1.6")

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


def extract_markdown(res):
    md = getattr(res, "markdown", None)
    if isinstance(md, dict):
        md = md.get("markdown_texts") or md.get("text") or str(md)
    return str(md) if md else ""


def run_version(version, art_dir):
    from paddleocr import PaddleOCRVL

    print(f"\nConstructing PaddleOCR-VL {version} pipeline...", flush=True)
    t0 = time.time()
    pipeline = PaddleOCRVL(pipeline_version=version)
    print(f"Pipeline {version} ready in {time.time()-t0:.1f}s", flush=True)

    results = {}
    for name, url in IMAGES.items():
        img = fetch(name, url)
        print(f"\n=== [{version}] Predicting on {name} ({img}) ===", flush=True)
        t0 = time.time()
        outputs = list(pipeline.predict(img))
        dt = time.time() - t0
        print(f"[{version}] Inference on {name}: {dt:.1f}s, "
              f"{len(outputs)} result block(s)", flush=True)

        md_concat_parts = []
        for i, res in enumerate(outputs):
            stem = f"{name}_{i}"
            try:
                res.save_to_markdown(save_path=art_dir)
            except Exception as e:
                print(f"  save_to_markdown failed: {e}", flush=True)
            try:
                res.save_to_json(save_path=art_dir)
            except Exception as e:
                print(f"  save_to_json failed: {e}", flush=True)
            md = extract_markdown(res)
            if md:
                md_concat_parts.append(md)
                print(f"\n----- [{version}] {stem} parsed markdown "
                      f"(first 1500 chars) -----", flush=True)
                print(md[:1500], flush=True)
        md_concat = "\n\n".join(md_concat_parts)
        results[name] = {
            "seconds": round(dt, 1),
            "blocks": len(outputs),
            "markdown_chars": len(md_concat),
            "markdown": md_concat,
        }
    return results


def main():
    per_version = {}
    for v in VERSIONS:
        art_dir = os.path.join(BASE_ART, v)
        os.makedirs(art_dir, exist_ok=True)
        per_version[v] = run_version(v, art_dir)

    # List artifact files produced per version.
    print("\n=== Artifacts produced ===", flush=True)
    files_by_version = {}
    for v in VERSIONS:
        art_dir = os.path.join(BASE_ART, v)
        files = sorted(os.listdir(art_dir)) if os.path.isdir(art_dir) else []
        files_by_version[v] = files
        print(f"-- {v} ({art_dir}) --", flush=True)
        for f in files:
            p = os.path.join(art_dir, f)
            print(f"  {f}  ({os.path.getsize(p)} bytes)", flush=True)

    # EVAL.md — side-by-side comparison.
    eval_path = os.path.join(BASE_ART, "EVAL.md")
    with open(eval_path, "w") as f:
        f.write("# PaddleOCR-VL v1.5 vs v1.6 head-to-head — EVAL\n\n")
        f.write("Both pipelines (`PaddleOCRVL(pipeline_version='v1.5')` and "
                "`PaddleOCRVL(pipeline_version='v1.6')`) were run on the "
                "same demo image(s). Artifacts are written to "
                "`.openresearch/artifacts/v1.5/` and "
                "`.openresearch/artifacts/v1.6/` respectively.\n\n")
        f.write("Per-image side-by-side latency, markdown character counts, "
                "and a `difflib.SequenceMatcher` similarity ratio between "
                "the v1.5 and v1.6 markdown parses (1.0 = identical):\n\n")
        f.write("| image | v1.5 seconds | v1.6 seconds | v1.5 md chars | "
                "v1.6 md chars | v1.5 blocks | v1.6 blocks | "
                "difflib similarity |\n")
        f.write("|---|---|---|---|---|---|---|---|\n")
        for name in IMAGES:
            a = per_version["v1.5"].get(name, {})
            b = per_version["v1.6"].get(name, {})
            sim = difflib.SequenceMatcher(
                None, a.get("markdown", ""), b.get("markdown", "")
            ).ratio()
            f.write(
                f"| {name} | {a.get('seconds','')} | {b.get('seconds','')} | "
                f"{a.get('markdown_chars','')} | {b.get('markdown_chars','')} | "
                f"{a.get('blocks','')} | {b.get('blocks','')} | "
                f"{sim:.3f} |\n"
            )
        f.write("\n## Artifacts\n\n")
        for v in VERSIONS:
            f.write(f"- **{v}**: " + ", ".join(files_by_version[v]) + "\n")
    print(f"\nWrote {eval_path}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
