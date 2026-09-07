"""Minimal CFO demo for tri-axis magnetic-flux-leakage signals."""

import argparse
import base64
import json
import struct
import zlib
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter


def robust_preprocess(raw, median_window=201):
    baseline = median_filter(raw, size=(median_window, 1, 1), mode="nearest")
    residual = raw - baseline
    center = np.median(residual, axis=0, keepdims=True)
    scale = 1.4826 * np.median(np.abs(residual - center), axis=0, keepdims=True)
    fallback = np.std(residual, axis=0, keepdims=True) + 1e-12
    return (residual - center) / np.where(scale > 1e-12, scale, fallback)


def circular_highpass(signal, removed_modes=2):
    spectrum = np.fft.rfft(signal, axis=2)
    spectrum[:, :, :removed_modes] = 0.0
    return np.fft.irfft(spectrum, n=signal.shape[2], axis=2)


def gaussian_kernel(channels=32, sigma=2.5):
    index = np.arange(channels, dtype=float)
    distance = np.minimum(index, channels - index)
    kernel = np.exp(-0.5 * (distance / sigma) ** 2)
    kernel -= np.mean(kernel)
    return kernel / (np.linalg.norm(kernel) + 1e-12)


def circular_matched_filter(signal, kernel):
    response = np.fft.rfft(signal, axis=2)
    kernel_spectrum = np.conj(np.fft.rfft(kernel))
    return np.fft.irfft(
        response * kernel_spectrum[None, None, :], n=signal.shape[2], axis=2
    )


def colocated_triaxis_fusion(response, radius=2):
    magnitude = np.abs(response)
    aligned = np.maximum.reduce(
        [np.roll(magnitude, shift, axis=2) for shift in range(-radius, radius + 1)]
    )
    channel_score = np.cbrt(aligned[:, 0] * aligned[:, 1] * aligned[:, 2])
    return np.max(channel_score, axis=1)


def centered_rms(score, window=51):
    half = window // 2
    cumulative = np.concatenate(([0.0], np.cumsum(score**2)))
    index = np.arange(len(score))
    left = np.maximum(0, index - half)
    right = np.minimum(len(score), index + half + 1)
    return np.sqrt((cumulative[right] - cumulative[left]) / (right - left))


def threshold_intervals(score, threshold, minimum_duration=40):
    intervals = []
    start = None
    for index, active in enumerate(score > threshold):
        if active and start is None:
            start = index
        elif not active and start is not None:
            if index - start >= minimum_duration:
                intervals.append((start, index - 1, float(np.max(score[start:index]))))
            start = None
    if start is not None and len(score) - start >= minimum_duration:
        intervals.append((start, len(score) - 1, float(np.max(score[start:]))))
    return intervals


def refine_boundaries(
    intervals, score, fraction=0.15, pad=20, max_duration=150, max_ratio=0.80
):
    refined = []
    for start, end, peak in intervals:
        left_limit = max(0, start - pad)
        right_limit = min(len(score) - 1, end + pad)
        segment = score[left_limit : right_limit + 1]
        peak_index = left_limit + int(np.argmax(segment))
        edge_count = min(10, len(segment))
        background = float(
            np.median(np.concatenate((segment[:edge_count], segment[-edge_count:])))
        )
        cutoff = background + fraction * max(0.0, float(score[peak_index]) - background)
        new_start = peak_index
        new_end = peak_index
        while new_start > left_limit and score[new_start - 1] >= cutoff:
            new_start -= 1
        while new_end < right_limit and score[new_end + 1] >= cutoff:
            new_end += 1
        old_duration = end - start + 1
        new_duration = new_end - new_start + 1
        if old_duration <= max_duration and new_duration <= max_ratio * old_duration:
            refined.append((new_start, new_end, peak))
        else:
            refined.append((start, end, peak))
    return refined


def interval_iou(first, second):
    intersection = max(0, min(first[1], second[1]) - max(first[0], second[0]) + 1)
    union = first[1] - first[0] + second[1] - second[0] + 2 - intersection
    return intersection / union if union else 0.0


def run_cfo(raw):
    preprocessed = robust_preprocess(raw)
    highpassed = circular_highpass(preprocessed)
    response = circular_matched_filter(highpassed, gaussian_kernel(raw.shape[2]))
    fused = colocated_triaxis_fusion(response)
    score = centered_rms(fused, 51)
    boundary_score = centered_rms(fused, 31)
    threshold = float(np.quantile(score, 0.925))
    intervals = threshold_intervals(score, threshold, 40)
    intervals = refine_boundaries(intervals, boundary_score)
    return response, fused, score, threshold, intervals


def png_data_url(values):
    values = np.asarray(values, dtype=float)
    low, high = np.quantile(values, [0.02, 0.98])
    normalized = np.clip((values - low) / max(high - low, 1e-12), 0.0, 1.0)
    pixels = np.asarray(255 * (1.0 - normalized), dtype=np.uint8)
    height, width = pixels.shape
    scanlines = b"".join(b"\x00" + pixels[row].tobytes() for row in range(height))

    def chunk(kind, payload):
        return (
            struct.pack(">I", len(payload))
            + kind
            + payload
            + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
        )

    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(scanlines, level=9))
    png += chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def plot_result(raw, response, score, threshold, truth, detected, output):
    width, height = 1000, 760
    left, plot_width = 75, 880
    heat_height, score_height = 190, 160
    raw_top, response_top, score_top = 45, 285, 540
    sample_count = len(raw)

    def xcoord(index):
        return left + index / max(sample_count - 1, 1) * plot_width

    raw_energy = np.sqrt(np.sum(raw**2, axis=1)).T[::-1]
    response_energy = np.sqrt(np.sum(response**2, axis=1)).T[::-1]
    score_max = max(float(np.max(score)), threshold) * 1.05
    points = " ".join(
        f"{xcoord(index):.2f},{score_top + score_height * (1.0 - value / score_max):.2f}"
        for index, value in enumerate(score)
    )
    threshold_y = score_top + score_height * (1.0 - threshold / score_max)
    truth_x = xcoord(truth[0])
    truth_width = xcoord(truth[1]) - truth_x

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,sans-serif;fill:#222}.title{font-size:18px;font-weight:600}.axis{font-size:14px}</style>',
    ]
    for top, values, title in (
        (raw_top, raw_energy, "Tri-axis MFL magnitude"),
        (response_top, response_energy, "CFO channel response"),
    ):
        svg.append(
            f'<image href="{png_data_url(values)}" x="{left}" y="{top}" width="{plot_width}" height="{heat_height}" preserveAspectRatio="none"/>'
        )
        svg.append(f'<rect x="{left}" y="{top}" width="{plot_width}" height="{heat_height}" fill="none" stroke="#333"/>')
        svg.append(f'<rect x="{truth_x:.2f}" y="{top}" width="{truth_width:.2f}" height="{heat_height}" fill="#d62728" opacity="0.14"/>')
        svg.append(f'<text x="{left}" y="{top-12}" class="title">{title}</text>')
        svg.append(f'<text x="22" y="{top+heat_height/2}" class="axis" transform="rotate(-90 22 {top+heat_height/2})">Sensor channel</text>')

    svg.append(f'<rect x="{left}" y="{score_top}" width="{plot_width}" height="{score_height}" fill="none" stroke="#333"/>')
    svg.append(f'<rect x="{truth_x:.2f}" y="{score_top}" width="{truth_width:.2f}" height="{score_height}" fill="#d62728" opacity="0.14"/>')
    for start, end, _ in detected:
        detected_x = xcoord(start)
        detected_width = xcoord(end) - detected_x
        svg.append(f'<rect x="{detected_x:.2f}" y="{score_top}" width="{detected_width:.2f}" height="{score_height}" fill="#1f77b4" opacity="0.14"/>')
    svg.append(f'<line x1="{left}" y1="{threshold_y:.2f}" x2="{left+plot_width}" y2="{threshold_y:.2f}" stroke="#ff7f0e" stroke-width="2" stroke-dasharray="8 5"/>')
    svg.append(f'<polyline points="{points}" fill="none" stroke="#111" stroke-width="1.7"/>')
    svg.append(f'<text x="{left}" y="{score_top-12}" class="title">Fused CFO score and localization</text>')
    svg.append(f'<text x="{width/2}" y="{height-18}" text-anchor="middle" class="axis">Sample index</text>')
    svg.append('</svg>')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(svg), encoding="utf-8")


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root / "data" / "cfo_example.npz")
    parser.add_argument("--output", type=Path, default=root / "outputs" / "cfo_demo.svg")
    args = parser.parse_args()

    with np.load(args.data) as sample:
        raw = sample["raw_mfl"].astype(float)
        truth = tuple(int(value) for value in sample["ground_truth_interval"])

    response, fused, score, threshold, detected = run_cfo(raw)
    plot_result(raw, response, score, threshold, truth, detected, args.output)
    best_iou = max(
        (interval_iou((start, end), truth) for start, end, _ in detected), default=0.0
    )
    result = {
        "samples": int(len(raw)),
        "ground_truth_interval": list(truth),
        "detected_intervals": [[int(start), int(end)] for start, end, _ in detected],
        "threshold": threshold,
        "best_temporal_iou": best_iou,
        "figure": str(args.output.resolve()),
    }
    result_path = args.output.with_suffix(".json")
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
