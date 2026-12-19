"""
ARTI 503 - Project Stage 3 (Group 2 - 9FA3)
Member 6: Arwa Alqahtani
Parallel Image Filtering (Gaussian Blur & Sharpening) using Multiprocessing
with Row Partitioning and Process Synchronization.
"""

import os
import time
import platform
import multiprocessing as mp
import numpy as np
from PIL import Image


# Exact kernels from Stage 1
GAUSSIAN_KERNEL = [
    [1 / 16, 2 / 16, 1 / 16],
    [2 / 16, 4 / 16, 2 / 16],
    [1 / 16, 2 / 16, 1 / 16],
]

SHARPEN_KERNEL = [
    [0, -1, 0],
    [-1, 5, -1],
    [0, -1, 0],
]


# ============================================================
# 1. Sequential Baselines (exact match to Stage 1)
# ============================================================

def convolve_sequential(img: np.ndarray, kernel: list) -> np.ndarray:
    """Apply a 3x3 convolution kernel sequentially with zero padding."""
    h, w = img.shape

    padded = np.zeros((h + 2, w + 2), dtype=np.float32)
    padded[1 : h + 1, 1 : w + 1] = img

    out = np.zeros((h, w), dtype=np.float32)

    k00, k01, k02 = kernel[0]
    k10, k11, k12 = kernel[1]
    k20, k21, k22 = kernel[2]

    for i in range(h):
        r0 = padded[i]
        r1 = padded[i + 1]
        r2 = padded[i + 2]
        for j in range(w):
            out[i, j] = (
                k00 * r0[j] + k01 * r0[j + 1] + k02 * r0[j + 2]
                + k10 * r1[j] + k11 * r1[j + 1] + k12 * r1[j + 2]
                + k20 * r2[j] + k21 * r2[j + 1] + k22 * r2[j + 2]
            )

    return np.clip(out, 0, 255).astype(np.uint8)


def gaussian_blur_sequential(img: np.ndarray) -> np.ndarray:
    return convolve_sequential(img, GAUSSIAN_KERNEL)


def sharpen_sequential(img: np.ndarray) -> np.ndarray:
    return convolve_sequential(img, SHARPEN_KERNEL)


# ============================================================
# 2. Partitioning & Parallel Worker (Disjoint Row Strips)
# ============================================================

def partition_rows(height: int, num_workers: int) -> list:
    """Divide [0, height) into balanced, non-overlapping row ranges."""
    num_workers = max(1, min(num_workers, height))
    base = height // num_workers
    rem = height % num_workers
    ranges = []
    start = 0
    for w_idx in range(num_workers):
        end = start + base + (1 if w_idx < rem else 0)
        ranges.append((start, end))
        start = end
    return ranges


def _worker_convolve_strip(args):
    """
    Worker function executed by each process.
    Receives a padded strip (including 1-row top & bottom halo) and writes
    only to its own local output buffer -> no shared state, no race condition.
    """
    start_row, end_row, padded_strip, kernel = args
    strip_h = end_row - start_row
    w = padded_strip.shape[1] - 2

    local_out = np.zeros((strip_h, w), dtype=np.float32)

    k00, k01, k02 = kernel[0]
    k10, k11, k12 = kernel[1]
    k20, k21, k22 = kernel[2]

    for i in range(strip_h):
        r0 = padded_strip[i]
        r1 = padded_strip[i + 1]
        r2 = padded_strip[i + 2]
        for j in range(w):
            local_out[i, j] = (
                k00 * r0[j] + k01 * r0[j + 1] + k02 * r0[j + 2]
                + k10 * r1[j] + k11 * r1[j + 1] + k12 * r1[j + 2]
                + k20 * r2[j] + k21 * r2[j + 1] + k22 * r2[j + 2]
            )

    return start_row, end_row, np.clip(local_out, 0, 255).astype(np.uint8)


def convolve_parallel(img: np.ndarray, kernel: list, num_workers: int) -> np.ndarray:
    """
    Parallel 3x3 convolution using multiprocessing.Pool:
    - Boundary handling: zero padding on full image before slicing halos.
    - Partitioning: horizontal row strips with 1-row halo overlap for reading.
    - Synchronization: Pool.map acts as a barrier; main process assembles
      disjoint strips in order without locks or race conditions.
    """
    h, w = img.shape

    # Zero padding once before partitioning
    padded = np.zeros((h + 2, w + 2), dtype=np.float32)
    padded[1 : h + 1, 1 : w + 1] = img

    row_ranges = partition_rows(h, num_workers)

    # Each task gets rows [start, end) + 1-row halo above & below: padded[start : end + 2]
    tasks = [
        (start, end, padded[start : end + 2, :], kernel)
        for (start, end) in row_ranges
    ]

    out = np.empty((h, w), dtype=np.uint8)

    with mp.Pool(processes=len(tasks)) as pool:
        results = pool.map(_worker_convolve_strip, tasks)

    # Synchronized assembly in the main process
    for start_row, end_row, strip_out in results:
        out[start_row:end_row, :] = strip_out

    return out


def gaussian_blur_parallel(img: np.ndarray, num_workers: int = 4) -> np.ndarray:
    return convolve_parallel(img, GAUSSIAN_KERNEL, num_workers)


def sharpen_parallel(img: np.ndarray, num_workers: int = 4) -> np.ndarray:
    return convolve_parallel(img, SHARPEN_KERNEL, num_workers)


# ============================================================
# 3. Benchmarking & Correctness Runner
# ============================================================

def run_benchmark(
    image_dir: str = "test_images",
    output_dir: str = "parallel_outputs",
    worker_counts: tuple = (1, 2, 4, 8),
    repeats: int = 3,
    verify_correctness: bool = True,
):
    os.makedirs(output_dir, exist_ok=True)

    image_names = [
        "small_256x256.png",
        "medium_512x512.png",
        "large_1024x1024.png",
        "xlarge_2048x2048.png",
        "xxlarge_4096x4096.png",
    ]

    print(f"System: {platform.system()} | Processor: {platform.processor()} | Logical CPUs: {os.cpu_count()}")
    print(f"Workers tested: {worker_counts} | Repeats per run: {repeats}\n")

    filters = [
        ("GaussianBlur", gaussian_blur_sequential, gaussian_blur_parallel),
        ("Sharpening", sharpen_sequential, sharpen_parallel),
    ]

    for fname in image_names:
        path = os.path.join(image_dir, fname)
        if not os.path.exists(path):
            print(f"[SKIP] Not found: {path}")
            continue

        img = np.array(Image.open(path).convert("L"), dtype=np.float32)
        h, w = img.shape
        print(f"=== Image: {fname} ({w}x{h}) ===")

        for filter_name, seq_fn, par_fn in filters:
            # Sequential baseline
            seq_times = []
            seq_out = None
            for _ in range(repeats):
                t0 = time.perf_counter()
                seq_out = seq_fn(img)
                seq_times.append(time.perf_counter() - t0)
            seq_avg = sum(seq_times) / len(seq_times)
            print(f"  [{filter_name}] Sequential avg: {seq_avg:.4f} s")

            # Parallel runs
            for nw in worker_counts:
                par_times = []
                par_out = None
                for _ in range(repeats):
                    t0 = time.perf_counter()
                    par_out = par_fn(img, num_workers=nw)
                    par_times.append(time.perf_counter() - t0)
                par_avg = sum(par_times) / len(par_times)
                speedup = seq_avg / par_avg if par_avg > 0 else 0.0
                efficiency = (speedup / nw) * 100.0

                match_str = ""
                if verify_correctness:
                    is_match = np.array_equal(seq_out, par_out)
                    match_str = f" | Match: {'PASS' if is_match else 'FAIL'}"

                print(
                    f"    Workers={nw}: avg={par_avg:.4f} s | "
                    f"Speedup={speedup:.2f}x | Efficiency={efficiency:.1f}%{match_str}"
                )

                # Save one sample output per filter (using max worker count)
                if nw == worker_counts[-1]:
                    out_name = f"{filter_name.lower()}_parallel_{fname}"
                    Image.fromarray(par_out).save(os.path.join(output_dir, out_name))
        print()


if __name__ == "__main__":
    mp.freeze_support()
    run_benchmark(
        image_dir="test_images",
        output_dir="parallel_outputs",
        worker_counts=(1, 2, 4, 8),
        repeats=3,
        verify_correctness=True,
    )