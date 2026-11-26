
from pathlib import Path
import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage

SEED = 31030
MIN_GAP = 5  # Seçilen kareler arasında en az 5 kare boşluk kuralı


def list_frame_files(folder_path: Path):
    """Klasördeki .tif/.tiff kare dosyalarını alfanümerik sırayla döndürür."""
    return sorted(
        list(folder_path.glob("*.tif")) + list(folder_path.glob("*.tiff")),
        key=lambda p: p.name,
    )


def inspect_dataset_structure(dataset_dir: Path):
    """01, 01_GT/TRA, 02 ve 02_GT/TRA dizinlerini ve temel piksel/bit özelliklerini inceler."""
    expected_dirs = {
        "train_raw": dataset_dir / "01",
        "train_tra": dataset_dir / "01_GT" / "TRA",
        "test_raw": dataset_dir / "02",
        "test_tra": dataset_dir / "02_GT" / "TRA",
    }

    summary = {}
    for key, path in expected_dirs.items():
        exists = path.exists()
        files = list_frame_files(path) if exists else []
        sample_info = None
        if files:
            img = tifffile.imread(files[0])
            sample_info = {
                "first_file": files[0].name,
                "shape": img.shape,
                "dtype": str(img.dtype),
                "min": int(img.min()),
                "max": int(img.max()),
                "mean": float(img.mean()),
                "std": float(img.std()),
            }
        summary[key] = {
            "exists": exists,
            "count": len(files),
            "sample": sample_info,
        }
    return summary


def select_spaced_indices(
    total_frames: int,
    n_select: int,
    min_gap: int,
    rng: np.random.Generator,
    forbidden=None,
):
    """Aralarında en az `min_gap` kare boşluk kalacak şekilde deterministik kare indeksleri seçer."""
    if forbidden is None:
        forbidden = set()

    forbidden_set = set(int(x) for x in forbidden)
    selected = []
    candidates = rng.permutation(total_frames)
    for idx in candidates:
        idx = int(idx)
        if idx in forbidden_set:
            continue
        if all(abs(idx - s) >= min_gap for s in selected):
            selected.append(idx)
            if len(selected) == n_select:
                break

    if len(selected) < n_select:
        allowed = [
            i for i in range(total_frames)
            if i not in forbidden_set and all(abs(i - s) >= min_gap for s in selected)
        ]
        while len(selected) < n_select and allowed:
            best_i = max(
                allowed,
                key=lambda cand: min([abs(cand - s) for s in selected] + [total_frames]),
            )
            selected.append(best_i)
            allowed = [
                i for i in allowed
                if i != best_i and abs(i - best_i) >= min_gap
            ]

    if len(selected) < n_select:
        remaining = [i for i in range(total_frames) if i not in selected and i not in forbidden_set]
        if not remaining:
            remaining = [i for i in range(total_frames) if i not in selected]
        for i in remaining[: (n_select - len(selected))]:
            selected.append(i)

    return sorted(selected[:n_select])


def count_cells_in_tra(tra_file: Path) -> int:
    """TRA etiket maskesindeki benzersiz hücre (0 hariç pozitif ID) sayısını döndürür."""
    mask = tifffile.imread(tra_file)
    unique_ids = np.unique(mask)
    cell_ids = unique_ids[unique_ids > 0]
    if len(cell_ids) == 0 and mask.max() > 0:
        _, n_comp = ndimage.label(mask > 0)
        return int(n_comp)
    return int(len(cell_ids))


def prepare_splits_and_ground_truth(
    dataset_dir: Path,
    results_dir: Path,
    seed: int = SEED,
    min_gap: int = MIN_GAP,
) -> pd.DataFrame:
    """
    Dev (10), Val (5) ve 3 blok halinde Test (5+5+5 = 15) karelerini deterministik seçer,
    Dev ve Val setleri için TRA referans hücre sayılarını çıkarır ve selected_frames.csv üretir.
    """
    results_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    train_raw_files = list_frame_files(dataset_dir / "01")
    train_tra_files = list_frame_files(dataset_dir / "01_GT" / "TRA")
    test_raw_files = list_frame_files(dataset_dir / "02")
    test_tra_files = list_frame_files(dataset_dir / "02_GT" / "TRA")

    tra_by_name = {p.name.replace("man_track", "t"): p for p in train_tra_files}
    test_tra_by_name = {p.name.replace("man_track", "t"): p for p in test_tra_files}

    dev_indices = select_spaced_indices(
        total_frames=len(train_raw_files),
        n_select=10,
        min_gap=min_gap,
        rng=rng,
        forbidden=set(),
    )

    forbidden_for_val = set(dev_indices)
    for d in dev_indices:
        for offset in range(-min_gap, min_gap + 1):
            forbidden_for_val.add(d + offset)

    val_indices = select_spaced_indices(
        total_frames=len(train_raw_files),
        n_select=5,
        min_gap=min_gap,
        rng=rng,
        forbidden=forbidden_for_val,
    )

    n_test = len(test_raw_files)
    block_edges = np.linspace(0, n_test, 4, dtype=int)
    test_records = []

    for block_id in range(3):
        start_i, end_i = int(block_edges[block_id]), int(block_edges[block_id + 1])
        block_indices = select_spaced_indices(
            total_frames=end_i - start_i,
            n_select=5,
            min_gap=min_gap,
            rng=rng,
            forbidden=set(),
        )
        for local_i in block_indices:
            global_i = start_i + local_i
            f_path = test_raw_files[global_i]
            test_records.append({
                "split": "test",
                "test_block": f"block_{block_id + 1}",
                "frame_index": global_i,
                "filename": f_path.name,
                "image_path": str(f_path),
                "gt_path": str(test_tra_by_name.get(f_path.name, "")),
                "gt_cell_count": np.nan,
            })

    rows = []

    for idx in dev_indices:
        f_path = train_raw_files[idx]
        gt_path = tra_by_name.get(f_path.name)
        gt_count = count_cells_in_tra(gt_path) if gt_path and gt_path.exists() else np.nan
        rows.append({
            "split": "dev",
            "test_block": None,
            "frame_index": idx,
            "filename": f_path.name,
            "image_path": str(f_path),
            "gt_path": str(gt_path) if gt_path else "",
            "gt_cell_count": gt_count,
        })

    for idx in val_indices:
        f_path = train_raw_files[idx]
        gt_path = tra_by_name.get(f_path.name)
        gt_count = count_cells_in_tra(gt_path) if gt_path and gt_path.exists() else np.nan
        rows.append({
            "split": "val",
            "test_block": None,
            "frame_index": idx,
            "filename": f_path.name,
            "image_path": str(f_path),
            "gt_path": str(gt_path) if gt_path else "",
            "gt_cell_count": gt_count,
        })

    rows.extend(test_records)
    df = pd.DataFrame(rows)
    out_csv = results_dir / "selected_frames.csv"
    df.to_csv(out_csv, index=False)
    return df
