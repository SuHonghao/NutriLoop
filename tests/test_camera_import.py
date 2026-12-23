"""只用临时目录和小样本测试映射，不读用户相册。"""
from base64 import b64decode
import csv
from pathlib import Path

from PIL import features
import pytest

from scripts import import_camera as camera

PNG = (Path(__file__).parent / "fixtures/example.png").read_bytes()
# 项目示例图的 14x11 JPEG 小样，测试用 EXIF 方向 6。源照片不在测试中重编码。
JPEG = b64decode(
    '/9j/4AAQSkZJRgABAQAASABIAAD/4QCARXhpZgAATU0AKgAAAAgABAEaAAUAAAABAAAAPgEbAAUAAAABAA'
    'AARgESAAMAAAABAAYAAIdpAAQAAAABAAAATgAAAAAAAABIAAAAAQAAAEgAAAABAAOgAQADAAAAAQABAACg'
    'AgAEAAAAAQAAAA6gAwAEAAAAAQAAAAsAAAAA/+0AOFBob3Rvc2hvcCAzLjAAOEJJTQQEAAAAAAAAOEJJTQ'
    'QlAAAAAAAQ1B2M2Y8AsgTpgAmY7PhCfv/AABEIAAsADgMBIgACEQEDEQH/xAAfAAABBQEBAQEBAQAAAAAA'
    'AAAAAQIDBAUGBwgJCgv/xAC1EAACAQMDAgQDBQUEBAAAAX0BAgMABBEFEiExQQYTUWEHInEUMoGRoQgjQr'
    'HBFVLR8CQzYnKCCQoWFxgZGiUmJygpKjQ1Njc4OTpDREVGR0hJSlNUVVZXWFlaY2RlZmdoaWpzdHV2d3h5'
    'eoOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4eLj5OXm5+'
    'jp6vHy8/T19vf4+fr/xAAfAQADAQEBAQEBAQEBAAAAAAAAAQIDBAUGBwgJCgv/xAC1EQACAQIEBAMEBwUE'
    'BAABAncAAQIDEQQFITEGEkFRB2FxEyIygQgUQpGhscEJIzNS8BVictEKFiQ04SXxFxgZGiYnKCkqNTY3OD'
    'k6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqCg4SFhoeIiYqSk5SVlpeYmZqio6Slpqeoqaqy'
    's7S1tre4ubrCw8TFxsfIycrS09TV1tfY2dri4+Tl5ufo6ery8/T19vf4+fr/2wBDAAICAgICAgMCAgMFAw'
    'MDBQYFBQUFBggGBgYGBggKCAgICAgICgoKCgoKCgoMDAwMDAwODg4ODg8PDw8PDw8PDw//2wBDAQICAgQE'
    'BAcEBAcQCwkLEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBD/3Q'
    'AEAAH/2gAMAwEAAhEDEQA/AP138G+HLbR/A9ro+hn7HHYRIY2JLuyuxLBi+4dT2FeEftbfDe48SaNoP2DR'
    'NO1y9sbiRNuoSSpCI5IlLttQ4MhZVwcDAyO9db+zY0l18DPB0t3LJcPdaek0rSyNIzySku7MWJJJYk+3av'
    'L/ANq/U9Rs7Hw/FaXUsKyS3BYI7LkqqAZwewJr8ox+dUMPh/Z06fvR0vZLayb011PuMpyarmeIiqk9Kmrv'
    'rur9T//Z'
)
WEBP = b64decode("UklGRiIAAABXRUJQVlA4IBYAAAAwAQCdASoBAAEADsD+JaQAA3AAAAAA")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def prepare(tmp, samples):
    root, out = tmp / "album", tmp / "candidates"
    root.mkdir()
    for file, raw in samples.items():
        path = root / file
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(raw)
    assert camera.scan(root, tmp / "plan") == len(samples)
    mapping = tmp / "plan/mapping.csv"
    return root, mapping, read(mapping), out


def assign(mapping, rows, *pairs):
    for r, (image_id, cond) in zip(rows, pairs):
        r.update(image_id=image_id, condition=cond)
    with mapping.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, camera.MAP)
        w.writeheader()
        w.writerows(rows)


def test_import_is_opt_in(tmp_path):
    root, mapping, rows, out = prepare(tmp_path, {"P01_1.png": PNG, "无关.png": b"bad"})
    assert rows[0]["suggested_id"] == "P01_1" and rows[0]["image_id"] == ""
    with pytest.raises(ValueError, match="尚未指定"):
        camera.apply_mapping(root, mapping, out)
    assign(mapping, rows, ("P01_1", "clear"))
    assert camera.apply_mapping(root, mapping, out) == 1
    assert (root / "P01_1.png").read_bytes() == (out / "P01_1.png").read_bytes() == PNG
    photos = read(out / "photos.csv")
    assert len(photos) == 150 and all(r["verified"] == "no" for r in photos)
    assert photos[0]["file"] == "P01_1.png" and photos[0]["note"]
    with pytest.raises(FileExistsError):
        camera.apply_mapping(root, mapping, out)


def test_same_names_and_orientation(tmp_path):
    root, mapping, rows, out = prepare(tmp_path, {"A/IMG.jpeg": JPEG, "B/IMG.jpeg": JPEG+b"changed"})
    assign(mapping, rows, ("P01_1", "clear"), ("P01_2", "tilt"))
    with pytest.raises(ValueError, match="像素重复"):
        camera.apply_mapping(root, mapping, out)
    assert not out.exists()
    assign(mapping, rows, ("P01_1", "clear"), ("", ""))
    camera.apply_mapping(root, mapping, out)
    audit, = read(out / "camera_audit.csv")
    assert (audit["exif_orientation"], audit["width"], audit["height"]) == ("6", "11", "14")
    assert audit["source_sha256"] == audit["file_sha256"]
    assert (out / "P01_1.jpg").read_bytes() == JPEG


@pytest.mark.skipif(not features.check("webp"), reason="Pillow 未启用 WebP")
def test_webp(tmp_path):
    root, mapping, rows, out = prepare(tmp_path, {"照片.WebP": WEBP})
    assign(mapping, rows, ("P15_1", "glare"))
    camera.apply_mapping(root, mapping, out)
    assert (out / "P15_1.webp").read_bytes() == WEBP


@pytest.mark.parametrize("slot,cond,why", [
    ("P01_1", "tilt", "重复位置"),
    ("P01_2", "clear", "同款条件"),
    ("P01_2", "tilt", "源文件重复"),
    ("P01_2", "low_light", "拍摄条件"),
    ("P39_2", "shadow", "拍摄条件"),
    ("P15_1", "", "同时填写"),
    ("P99_1", "clear", "同时填写"),
])
def test_conflicts(tmp_path, slot, cond, why):
    root, mapping, rows, out = prepare(tmp_path, {"x.png": PNG, "y.png": PNG})
    assign(mapping, rows, ("P01_1", "clear"), (slot, cond))
    with pytest.raises(ValueError, match=why):
        camera.apply_mapping(root, mapping, out)
    assert not out.exists()


def test_tampering(tmp_path):
    root, mapping, rows, out = prepare(tmp_path, {"sample.png": PNG})
    assign(mapping, rows, ("P01_1", "clear"))
    (root / "sample.png").write_bytes(b"replaced")
    with pytest.raises(ValueError, match="摘要"):
        camera.apply_mapping(root, mapping, out)
    rows[0]["source_path"] = "../sample.png"
    assign(mapping, rows, ("P01_1", "clear"))
    with pytest.raises(ValueError, match="越界"):
        camera.apply_mapping(root, mapping, out)
    with pytest.raises(ValueError, match="之外"):
        camera.scan(root, root / "plan")
    assert not out.exists()


@pytest.mark.parametrize("output,ok", [(b"jpeg header only", False), (JPEG, True)])
def test_sips_result_must_decode(monkeypatch, tmp_path, output, ok):
    root, mapping, rows, out = prepare(tmp_path, {"手机.HEIC": b"fake-heic"})
    assign(mapping, rows, ("P01_1", "clear"))
    monkeypatch.setattr(camera.sys, "platform", "darwin")

    def simulated_sips(*args):
        if args[0] == "-g":
            return "  format: heic\n  pixelWidth: 14\n  pixelHeight: 11\n  orientation: 6\n"
        args[-1].write_bytes(output)
        return ""
    monkeypatch.setattr(camera, "sips", simulated_sips)
    if ok:
        assert camera.apply_mapping(root, mapping, out) == 1
        assert (out / "P01_1.jpg").read_bytes() == JPEG
    else:
        with pytest.raises(ValueError, match="校验失败"):
            camera.apply_mapping(root, mapping, out)
        assert not out.exists()
    assert (root / "手机.HEIC").read_bytes() == b"fake-heic"
