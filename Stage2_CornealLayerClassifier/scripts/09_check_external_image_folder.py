import argparse
from collections import Counter
from pathlib import Path

from PIL import Image
from tqdm import tqdm


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def main():
    parser = argparse.ArgumentParser(description="Check an external image folder before Stage2 inference.")
    parser.add_argument("--image-dir", required=True, help="Folder containing external validation images")
    parser.add_argument("--report-name", default="external_image_check_report.txt", help="Output report filename")
    args = parser.parse_args()

    image_dir = Path(args.image_dir)
    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    all_files = [p for p in image_dir.rglob("*") if p.is_file()]
    extension_counts = Counter(p.suffix.lower() or "<no_extension>" for p in all_files)
    image_files = [p for p in all_files if p.suffix.lower() in IMAGE_EXTENSIONS]

    readable = []
    unreadable = []
    sizes = Counter()

    for path in tqdm(image_files, desc="Checking images"):
        try:
            with Image.open(path) as img:
                img.verify()
                sizes[img.size] += 1
            readable.append(path)
        except Exception as exc:
            unreadable.append((path, str(exc)))

    report_lines = [
        f"Image directory: {image_dir}",
        f"Total files: {len(all_files)}",
        f"Recognized image files: {len(image_files)}",
        f"Readable image files: {len(readable)}",
        f"Unreadable image files: {len(unreadable)}",
        "",
        "Extension counts:",
    ]
    for suffix, count in sorted(extension_counts.items()):
        report_lines.append(f"  {suffix}: {count}")

    report_lines.extend(["", "Image size counts:"])
    for size, count in sizes.most_common(20):
        report_lines.append(f"  {size[0]}x{size[1]}: {count}")

    if unreadable:
        report_lines.extend(["", "Unreadable files:"])
        for path, error in unreadable[:100]:
            report_lines.append(f"  {path}: {error}")
        if len(unreadable) > 100:
            report_lines.append(f"  ... {len(unreadable) - 100} more unreadable files omitted")

    report_path = image_dir / args.report_name
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    print("\n".join(report_lines[:12]))
    print(f"Saved full report: {report_path}")

    if not image_files:
        raise RuntimeError("No supported image files found. Supported: jpg, jpeg, png, bmp, tif, tiff")
    if unreadable:
        raise RuntimeError("Some image files could not be opened. See the report before running inference.")


if __name__ == "__main__":
    main()
