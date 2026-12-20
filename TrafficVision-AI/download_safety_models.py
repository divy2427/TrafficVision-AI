from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
from shutil import copyfileobj


MODELS = {
    "helmets.onnx": (
        "2vhoc/helmet-detection-traffic/resolve/7e46b9388b05c497ed776026108b5ee7f08f0a41/stage2/mu_bien_so_stage2.onnx",
        "17856bd41584318cd4bdc8e4e49eb89593a8bdd93f98d55d31c9537505ded2ec",
    ),
    "riders.onnx": (
        "jashwanthpeddisetty0712/violation-detection-yolov8/resolve/5ca9256d2bc1f6536247ebda01ab5b86da02dbc9/best.onnx",
        "e0f770f3c33cb510222c0a678a45521ad27834617d01bfb6c67774be65670dd8",
    ),
    "seatbelt.onnx": (
        "RISEF/yolov11s-seatbelt/resolve/0187cdb3cd65b14ce450ba3777e59b951dc1620f/weights/best.onnx",
        "bb945fdd1750dc4fdd98b4683a605ac6a1c9c7f4417324faf76b0c1b4f319df2",
    ),
}


def checksum(path):
    digest = sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent / "models"
    folder.mkdir(exist_ok=True)
    for name, (url, expected) in MODELS.items():
        target = folder / name
        if target.is_file() and checksum(target) == expected:
            continue
        temporary = target.with_suffix(".part")
        try:
            print(f"Downloading {name}...", flush=True)
            with urlopen("https://huggingface.co/" + url, timeout=60) as source, temporary.open("wb") as output:
                copyfileobj(source, output)
            if checksum(temporary) != expected:
                raise ValueError("Model checksum does not match.")
            temporary.replace(target)
        except (OSError, ValueError) as error:
            print(f"Could not download {name}: {error}. Run this script again to retry.")
        finally:
            temporary.unlink(missing_ok=True)
