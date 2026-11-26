
from pathlib import Path
import numpy as np
import pandas as pd
import tifffile
import matplotlib.pyplot as plt
from scipy import ndimage
from skimage.color import label2rgb
from skimage.filters import threshold_otsu


def to_grayscale_float(img: np.ndarray) -> np.ndarray:
    """Görüntüyü gri seviye float formatına dönüştürür."""
    if img.ndim == 3:
        img = img.mean(axis=-1)
    return img.astype(np.float32)


def segment_baseline_otsu(img: np.ndarray, min_area: int = 25):
    """
    Sabit Otsu eşikleme + Connected Component Labeling (8-komşuluk) ile hücre sayımı yapar.
    Dönüş: (pred_count, binary_mask, labeled_mask, otsu_thresh)
    """
    gray = to_grayscale_float(img)
    thresh = float(threshold_otsu(gray))
    binary = gray > thresh

    structure = np.ones((3, 3), dtype=int)  # 8-komşuluk
    labeled, num_features = ndimage.label(binary, structure=structure)

    if min_area > 0 and num_features > 0:
        counts = np.bincount(labeled.ravel())
        valid_labels = np.where(counts >= min_area)[0]
        valid_labels = valid_labels[valid_labels != 0]

        filtered_mask = np.isin(labeled, valid_labels)
        labeled_clean, final_count = ndimage.label(filtered_mask, structure=structure)
        return int(final_count), filtered_mask, labeled_clean, thresh

    return int(num_features), binary, labeled, thresh


def save_intensity_histogram(
    gray: np.ndarray,
    otsu_thresh: float,
    filename: str,
    out_path: Path,
    bins: int = 128,
):
    """Gri seviye piksel yoğunluk histogramını ve Otsu eşik çizgisini ayrı grafik olarak kaydeder."""
    vals = gray.ravel()
    p_low, p_high = np.percentile(vals, (0.2, 99.5))

    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    ax.hist(
        vals,
        bins=bins,
        range=(float(p_low), float(p_high)),
        color="#4C72B0",
        alpha=0.85,
        edgecolor="none",
    )
    ax.axvline(
        otsu_thresh,
        color="#D62728",
        linestyle="--",
        linewidth=1.8,
        label=f"Otsu Eşiği ({otsu_thresh:.1f})",
    )
    ax.axvline(
        float(vals.mean()),
        color="#2CA02C",
        linestyle=":",
        linewidth=1.5,
        label=f"Ortalama ({vals.mean():.1f})",
    )

    ax.set_yscale("log")
    ax.set_title(f"Piksel Yoğunluk Histogramı — {filename}")
    ax.set_xlabel("Gri Seviye Yoğunluğu")
    ax.set_ylabel("Piksel Sayısı (Log)")
    ax.legend(loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def save_baseline_visual(
    gray: np.ndarray,
    binary_mask: np.ndarray,
    labeled_mask: np.ndarray,
    filename: str,
    gt_count: int,
    pred_count: int,
    otsu_thresh: float,
    out_path: Path,
):
    """Ham görüntü, yoğunluk histogramı + Otsu eşiği, Otsu maskesi ve CCL sonucunu 4 panel halinde kaydeder."""
    p2, p98 = np.percentile(gray, (2, 98))
    norm_img = np.clip((gray - p2) / (p98 - p2 + 1e-8), 0, 1)

    overlay = label2rgb(labeled_mask, image=norm_img, bg_label=0, alpha=0.45)

    fig, axes = plt.subplots(1, 4, figsize=(20, 4.8), dpi=150)

    # 1. Ham Görüntü
    axes[0].imshow(norm_img, cmap="gray")
    axes[0].set_title(f"Ham Görüntü ({filename})\nMean: {gray.mean():.1f}, Max: {gray.max():.0f}")
    axes[0].axis("off")

    # 2. Yoğunluk Histogramı + Otsu Eşiği
    vals = gray.ravel()
    p_low, p_high = np.percentile(vals, (0.2, 99.5))
    axes[1].hist(vals, bins=100, range=(float(p_low), float(p_high)), color="#4C72B0", alpha=0.85)
    axes[1].axvline(otsu_thresh, color="#D62728", linestyle="--", linewidth=1.6, label=f"Otsu={otsu_thresh:.1f}")
    axes[1].axvline(float(vals.mean()), color="#2CA02C", linestyle=":", linewidth=1.3, label=f"Mean={vals.mean():.1f}")
    axes[1].set_yscale("log")
    axes[1].set_title("Yoğunluk Histogramı (Log)")
    axes[1].set_xlabel("Piksel Yoğunluğu")
    axes[1].set_ylabel("Frekans")
    axes[1].legend(fontsize=8, loc="upper right")
    axes[1].grid(True, linestyle="--", alpha=0.25)

    # 3. Otsu İkili Maske
    axes[2].imshow(binary_mask, cmap="gray")
    axes[2].set_title(f"Otsu Maskesi (Eşik={otsu_thresh:.1f})")
    axes[2].axis("off")

    # 4. CCL Sonucu
    axes[3].imshow(overlay)
    err = pred_count - gt_count
    axes[3].set_title(f"CCL Sonucu: Tahmin={pred_count} | Gerçek={gt_count} (Hata={err:+d})")
    axes[3].axis("off")

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_baseline_evaluation(
    splits_csv: Path,
    results_dir: Path,
    split: str = "dev",
    min_area: int = 25,
    output_vis_dir: Path = None,
    output_hist_dir: Path = None,
) -> pd.DataFrame:
    """
    Belirtilen split (varsayılan 'dev') üzerinde baseline Otsu + CCL modelini çalıştırır,
    metrikleri CSV'ye kaydeder, output_vis_dir verilirse 4 panelli görselleri ve
    output_hist_dir verilirse bireysel histogram grafiklerini üretir.
    """
    results_dir.mkdir(parents=True, exist_ok=True)
    if output_vis_dir is not None:
        output_vis_dir = Path(output_vis_dir)
        output_vis_dir.mkdir(parents=True, exist_ok=True)
    if output_hist_dir is not None:
        output_hist_dir = Path(output_hist_dir)
        output_hist_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(splits_csv)
    sub = df[df["split"] == split].copy()

    records = []
    for _, row in sub.iterrows():
        img_path = Path(row["image_path"])
        img = tifffile.imread(img_path)
        gray = to_grayscale_float(img)

        pred_count, binary_mask, labeled_mask, thresh = segment_baseline_otsu(
            gray, min_area=min_area
        )
        gt_count = int(row["gt_cell_count"])
        abs_err = abs(pred_count - gt_count)

        if output_vis_dir is not None:
            vis_file = output_vis_dir / f"{img_path.stem}_baseline_vis.png"
            save_baseline_visual(
                gray=gray,
                binary_mask=binary_mask,
                labeled_mask=labeled_mask,
                filename=row["filename"],
                gt_count=gt_count,
                pred_count=pred_count,
                otsu_thresh=thresh,
                out_path=vis_file,
            )

        if output_hist_dir is not None:
            hist_file = output_hist_dir / f"{img_path.stem}_hist.png"
            save_intensity_histogram(
                gray=gray,
                otsu_thresh=thresh,
                filename=row["filename"],
                out_path=hist_file,
            )

        # Eşik üstü ve eşik altı piksel oranları (histogram bölünme analizi)
        fg_ratio = float((gray > thresh).mean() * 100.0)

        records.append({
            "split": split,
            "frame_index": int(row["frame_index"]),
            "filename": row["filename"],
            "mean_brightness": float(gray.mean()),
            "std_brightness": float(gray.std()),
            "otsu_threshold": thresh,
            "foreground_pixel_pct": round(fg_ratio, 3),
            "gt_cell_count": gt_count,
            "pred_cell_count": pred_count,
            "error": pred_count - gt_count,
            "abs_error": abs_err,
        })

    res_df = pd.DataFrame(records)
    out_csv = results_dir / f"baseline_{split}_evaluation.csv"
    res_df.to_csv(out_csv, index=False)
    return res_df
