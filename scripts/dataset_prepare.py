import argparse
import random
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Prepare custom dataset splits for Depth-Anything-V2 metric_depth training."
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.9,
        help="Fraction of samples to use for training (rest for validation). Default: 0.9",
    )
    parser.add_argument(
        "--split-name",
        type=str,
        default="custom",
        help="Name of the split subfolder under metric_depth/dataset/splits. Default: custom",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for shuffling. Default: 42",
    )
    args = parser.parse_args()

    # Project root: this script is expected to live in D:\Coding\3D-Point-Cloud
    project_root = Path(__file__).resolve().parent

    images_dir = project_root / "datasets" / "images"
    depth_dir = project_root / "datasets" / "depth"

    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    if not depth_dir.is_dir():
        raise FileNotFoundError(f"Depth directory not found: {depth_dir}")

    # Collect image–depth pairs by matching basename (e.g., 00001.png in both folders)
    image_files = sorted(images_dir.glob("*.png"))
    pairs = []

    for img_path in image_files:
        depth_path = depth_dir / img_path.name
        if depth_path.is_file():
            # Use absolute paths so metric_depth dataset loaders can read them directly
            pairs.append((img_path.resolve(), depth_path.resolve()))
        else:
            # If you want, you can print or log missing depth files here
            # print(f"Warning: depth not found for {img_path.name}")
            pass

    if not pairs:
        raise RuntimeError("No image–depth pairs found. Check your datasets/images and datasets/depth folders.")

    print(f"Found {len(pairs)} image–depth pairs.")

    # Shuffle and split into train/val
    random.seed(args.seed)
    random.shuffle(pairs)

    n_train = int(len(pairs) * args.train_ratio)
    train_pairs = pairs[:n_train]
    val_pairs = pairs[n_train:]

    print(f"Using {len(train_pairs)} samples for TRAIN and {len(val_pairs)} for VAL.")

    # Output split files in Depth-Anything-V2/metric_depth/dataset/splits/<split-name>/
    splits_dir = (
        project_root
        / "Depth-Anything-V2"
        / "metric_depth"
        / "dataset"
        / "splits"
        / args.split_name
    )
    splits_dir.mkdir(parents=True, exist_ok=True)

    train_txt = splits_dir / "train.txt"
    val_txt = splits_dir / "val.txt"

    def write_split(path, subset):
        with path.open("w", encoding="utf-8") as f:
            for img_path, depth_path in subset:
                # Each line: "image_path depth_path"
                # Depth-Anything-V2 loaders just read these strings and pass to cv2/h5py.
                f.write(f"{img_path.as_posix()} {depth_path.as_posix()}\n")

    write_split(train_txt, train_pairs)
    write_split(val_txt, val_pairs)

    print(f"Wrote train split to: {train_txt}")
    print(f"Wrote val split to:   {val_txt}")
    print("Now you can point a custom Dataset class at these list files in metric_depth.")


if __name__ == "__main__":
    main()