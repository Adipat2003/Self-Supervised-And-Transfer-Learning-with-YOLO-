from pathlib import Path
import xml.etree.ElementTree as ET

from src.config import VOC_CLASSES


data = Path(__file__).resolve().parent / "data"
for directory, split, output in (
    ("VOC2007", "trainval", "voc2007.txt"),
    ("VOC2007test", "test", "voc2007test.txt"),
):
    root = data / "VOCdevkit_2007" / directory
    image_ids = (root / "ImageSets" / "Main" / f"{split}.txt").read_text().split()
    with (data / output).open("w") as result:
        for image_id in image_ids:
            annotation = ET.parse(root / "Annotations" / f"{image_id}.xml").getroot()
            parts = [f"{image_id}.jpg"]
            for obj in annotation.findall("object"):
                box = obj.find("bndbox")
                parts.extend(box.findtext(name) for name in ("xmin", "ymin", "xmax", "ymax"))
                parts.append(str(VOC_CLASSES.index(obj.findtext("name"))))
            result.write(" ".join(parts) + "\n")
