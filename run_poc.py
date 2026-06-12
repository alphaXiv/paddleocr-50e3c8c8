#!/usr/bin/env python3
"""Minimal proof-of-concept for PaddleOCR-VL-1.6 (arXiv 2606.03264).

Runs both the released v1.5 and v1.6 pipelines (PP-DocLayoutV3 layout
analysis + the compact ~0.9B VLM recognizer) on the same document image(s)
and writes the structured Markdown/JSON parses to
.openresearch/artifacts/<version>/. EVAL.md contains one row per
(image, version) pair so v1.6's claimed improvement over v1.5 can actually
be A/B'd from the same harness instead of running v1.6 in isolation.

Hardened vs the first attempt: explicit GPU device, startup device
diagnostics, and a hard per-image wall-clock guard so the run can never hang
silently.
"""
import os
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
        urllib.request.urlretrieve(url, path)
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
    # Force default device to GPU and time a matmul to prove it runs on GPU.
    try:
        paddle.set_device("gpu:0")
        a = paddle.randn([2048, 2048])
        b = paddle.randn([2048, 2048])
        paddle.device.cuda.synchronize()
        t0 = time.time()
        for _ in range(20):
            c = paddle.matmul(a, b)
        paddle.device.cuda.synchronize()
        dt = time.time() - t0
        print(f"GPU matmul 20x2048^3: {dt:.3f}s "
              f"({20*2*2048**3/dt/1e12:.1f} TFLOP/s) -> GPU OK", flush=True)
    except Exception as e:
        print("GPU matmul failed:", e, flush=True)


def main():
    device_diagnostics()

    from paddleocr import PaddleOCRVL
    pipelines = []
    for ver in ("v1.5", "v1.6"):
        print(f"\nConstructing PaddleOCR-VL {ver} pipeline on gpu...",
              flush=True)
        t0 = time.time()
        p = PaddleOCRVL(pipeline_version=ver, device="gpu:0")
        print(f"Pipeline {ver} ready in {time.time()-t0:.1f}s", flush=True)
        pipelines.append((ver, p))

    summary = []
    for name, url in IMAGES.items():
        img = fetch(name, url)
        for ver, pipeline in pipelines:
            print(f"\n=== Predicting on {name} with {ver} ({img}) ===",
                  flush=True)
            signal.signal(signal.SIGALRM, _alarm)
            signal.alarm(PER_IMAGE_TIMEOUT)
            t0 = time.time()
            try:
                outputs = list(pipeline.predict(img))
            except Timeout:
                print(f"!! TIMEOUT after {PER_IMAGE_TIMEOUT}s on {name} "
                      f"({ver})", flush=True)
                summary.append({"image": name, "version": ver,
                                "seconds": PER_IMAGE_TIMEOUT,
                                "blocks": -1, "markdown_chars": 0})
                continue
            finally:
                signal.alarm(0)
            dt = time.time() - t0
            print(f"Inference on {name} ({ver}): {dt:.1f}s, "
                  f"{len(outputs)} result block(s)", flush=True)

            ver_tag = ver.replace(".", "_")
            ver_dir = os.path.join(ART, ver_tag)
            os.makedirs(ver_dir, exist_ok=True)
            md_chars = 0
            for i, res in enumerate(outputs):
                stem = f"{name}_{ver_tag}_{i}"
                try:
                    res.save_to_markdown(save_path=ver_dir)
                except Exception as e:
                    print(f"  save_to_markdown failed: {e}", flush=True)
                try:
                    res.save_to_json(save_path=ver_dir)
                except Exception as e:
                    print(f"  save_to_json failed: {e}", flush=True)
                md = getattr(res, "markdown", None)
                if isinstance(md, dict):
                    md = md.get("markdown_texts") or md.get("text") or str(md)
                if md:
                    md_chars += len(str(md))
                    print(f"\n----- {stem} parsed markdown "
                          f"(first 2000 chars) -----", flush=True)
                    print(str(md)[:2000], flush=True)
            summary.append({"image": name, "version": ver,
                            "seconds": round(dt, 1),
                            "blocks": len(outputs),
                            "markdown_chars": md_chars})

    files = []
    for root, _, fnames in os.walk(ART):
        for fn in fnames:
            full = os.path.join(root, fn)
            files.append(os.path.relpath(full, ART))
    files.sort()
    print("\n=== Artifacts produced ===", flush=True)
    for f in files:
        p = os.path.join(ART, f)
        print(f"  {f}  ({os.path.getsize(p)} bytes)", flush=True)

    eval_path = os.path.join(ART, "EVAL.md")
    with open(eval_path, "w") as f:
        f.write("# PaddleOCR-VL v1.5 vs v1.6 minimal repro — EVAL\n\n")
        f.write("Same images run through both the v1.5 and v1.6 pipelines "
                "(PP-DocLayoutV3 + VLM) so v1.6's claimed improvement over "
                "v1.5 can be A/B'd directly.\n\n")
        f.write("| image | version | seconds | blocks | markdown chars |\n")
        f.write("|---|---|---|---|---|\n")
        for s in summary:
            f.write(f"| {s['image']} | {s['version']} | {s['seconds']} | "
                    f"{s['blocks']} | {s['markdown_chars']} |\n")
        f.write("\nArtifacts: " + ", ".join(files) + "\n")
    print(f"\nWrote {eval_path}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
