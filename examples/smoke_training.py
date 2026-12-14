"""Generate two synthetic CVAT groups and check preparation of all three tasks."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]


def main():
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        bundle = root / "bundle"
        bundle.mkdir()
        items = []
        annotations = ET.Element("annotations")
        for group in range(2):
            for identity in range(2):
                name = f"synthetic-{group}-{identity}.jpg"
                path = bundle / name
                image = Image.new("RGB", (96, 96), (10 + group * 70, 60 + identity * 100, 120))
                draw = ImageDraw.Draw(image)
                draw.rectangle((15, 15, 45, 45), fill="white")
                draw.polygon([(54, 50), (82, 50), (78, 80), (54, 80)], fill="orange")
                draw.polygon([(52, 17), (79, 18), (80, 43), (52, 40)], fill="green")
                image.save(path)
                items.append({
                    "export_name": name, "source_image": name, "video_id": f"synthetic-{group}",
                    "width": 96, "height": 96, "sha256": sha256(path.read_bytes()).hexdigest(),
                })
                frame = ET.SubElement(annotations, "image", name=name, width="96", height="96")
                cat = ET.SubElement(frame, "box", label="cat", xtl="15", ytl="15", xbr="45", ybr="45")
                ET.SubElement(cat, "attribute", name="cat_id").text = ["cat_a", "cat_b"][identity]
                ET.SubElement(frame, "polygon", label="sofa", points="54,50;82,50;78,80;54,80")
                ET.SubElement(frame, "polygon", label="litter_box", points="52,17;79,18;80,43;52,40")
        (bundle / "labeling-manifest.json").write_text(
            json.dumps({"schema_version": 1, "image_root": ".", "items": items}), encoding="utf-8"
        )
        with ZipFile(bundle / "cvat-export.zip", "w") as archive:
            archive.writestr("annotations.xml", ET.tostring(annotations))
        output = root / "output"
        subprocess.run([sys.executable, str(ROOT / "workstation/train_models.py"), "--task", "all",
                        "--bundle", str(bundle), "--only-specified", "--output", str(output),
                        "--prepare-only"], cwd=ROOT, check=True)
        counts = json.loads((output / "datasets/identity/identity-manifest.json").read_text(encoding="utf-8"))["counts"]
        assert counts == {"train": {"cat_a": 1, "cat_b": 1}, "val": {"cat_a": 1, "cat_b": 1}}
        print("Synthetic CVAT export, YOLO detection/segmentation datasets and identity crops passed")


if __name__ == "__main__":
    main()
