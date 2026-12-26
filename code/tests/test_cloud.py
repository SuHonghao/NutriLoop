"""只验证环境拒绝、样本清单、预处理和解码，不导入模型框架、不调用训练函数。"""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image

from core.inference import (LABELS, checked, decode_ctc, decode_yolo, det_input, group_tokens,
                            rec_input)
from scripts.cloud_runtime import ref, register, require_cloud, save, thresholds
from scripts.train_baseline_and_round import dataset_files, validate_cfg, verify_run


def cfg():
    path = Path(__file__).resolve().parents[1] / "configs/training.json"
    return json.loads(path.read_text(encoding="utf-8"))


class TestCloudGate(TestCase):
    def test_reject_local_and_untrusted(self):
        with patch.dict(os.environ, {}, clear=True):
            with patch("platform.system", return_value="Darwin"):
                with self.assertRaisesRegex(RuntimeError, "本机"):
                    require_cloud(train=True)
            with patch("platform.system", return_value="Linux"):
                with self.assertRaisesRegex(RuntimeError, "未识别"):
                    require_cloud(train=True)
                os.environ.update(X_IDE_SPACE_HOST="fakecloudstudio.net", X_IDE_SPACE_REGION="ap1",
                                  X_IDE_SPACE_KEY="abcdefgh1234")
                with self.assertRaisesRegex(RuntimeError, "未识别"):
                    require_cloud(train=True)
                os.environ["X_IDE_SPACE_HOST"] = "cloudstudio.club"
                with self.assertRaisesRegex(RuntimeError, "显式"):
                    require_cloud(train=True)

    def test_registry_and_evidence(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            register(root, {"model_version": "R0"})
            with self.assertRaises(FileExistsError):
                register(root, {"model_version": "R0"})
            path = root / "registry/thresholds.json"
            path.write_text('{"det":0.8,"rec":0.7}')
            witness = ref(root, path)
            Path(str(path) + ".sha256").write_text(witness["sha256"])
            self.assertEqual(thresholds(root)["det"], 0.8)
            path.write_text("{}")
            with self.assertRaises(ValueError):
                thresholds(root)
            with self.assertRaises(ValueError):
                checked(root, witness)

    def test_model_identity(self):
        # 仅模拟文件摘要和注册表，分区与快照完整性由独立数据用例覆盖。
        with TemporaryDirectory() as tmp, patch("scripts.export_snapshot.verify_snapshot"):
            root = Path(tmp)
            manifest = root / "data_assets/snapshots/R0/manifest.json"
            save(manifest, {"test_only": True})
            sample = root / "sample.bin"
            sample.write_bytes(b"not-a-model")
            files = {k: ref(root, sample) for k in ("det", "rec", "alphabet", "architecture")}
            config = dict(cfg(), code_commit="a"*40, initial=files)
            save(root / "config.json", config)
            entry = dict(model_version="R0", dataset_version="R0", git_commit=config["code_commit"],
                         train_config_path="config.json", config_sha256=ref(root, root / "config.json")["sha256"],
                         manifest_sha256=ref(root, manifest)["sha256"], initial=files,
                         weights={k: files[k] for k in ("det", "rec")},
                         completed_steps={k: config[k]["max_steps"] for k in ("det", "rec")})
            register(root, entry)
            self.assertEqual(verify_run(root, "R0"), entry)
            registry = root / "registry/model_registry.json"
            save(registry, {"R0": dict(entry, git_commit="b"*40)}, replace=True)
            with self.assertRaisesRegex(ValueError, "代码版本"):
                verify_run(root, "R0")
            save(registry, {"R0": dict(entry, completed_steps={"det": 0, "rec": 0})}, replace=True)
            with self.assertRaisesRegex(ValueError, "优化步数"):
                verify_run(root, "R0")
            save(registry, {"R0": entry}, replace=True)
            sample.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "摘要"):
                verify_run(root, "R0")

    def test_dictionary_and_config(self):
        conf = cfg()
        validate_cfg(conf)
        conf["augmentation"]["flip_lr"] = True
        with self.assertRaisesRegex(ValueError, "翻转"):
            validate_cfg(conf)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("yolo/images/q.png", "yolo/labels/q.txt", "paddle_rec/crop.png"):
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).touch()
            gt = root / "paddle_rec/rec_gt.txt"
            gt.write_text("crop.png\t钠 680mg 34%\n" * 3, encoding="utf-8")
            manifest = {"images": [{"image_id": "q"}]}
            chars = "能量蛋白质钠千焦千卡kJkcal克毫克gmg0123456789.% "
            pairs, lines = dataset_files(root, manifest, chars)
            self.assertEqual((len(pairs), len(lines)), (1, 3))
            with self.assertRaisesRegex(ValueError, "字典"):
                dataset_files(root, manifest, chars.replace("%", ""))
            gt.write_text("../unsafe\tx\n")
            with self.assertRaisesRegex(ValueError, "越界"):
                dataset_files(root, manifest, chars)


class TestPredictionFormat(TestCase):
    def test_cold_named_rows(self):
        def block(x, y, text):
            return ([[x,y], [x+50,y+5], [x+50,y+15], [x,y+10]], (text, .91))

        rows = group_tokens([block(0, 0, "钙"), block(60, 6, "32 mg"),
                             block(0, 25, "钠"), block(60, 31, "680 mg"), block(120, 37, "34%")])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["text"], "钠 680 mg 34%")
        self.assertEqual(rows[0]["row_label"], "sodium_row")
        self.assertEqual(rows[0]["bbox"], [0, 25, 170, 52])
        self.assertIsNone(rows[0]["det_conf"])

    def test_ctc_and_rec_input(self):
        img = Image.new("RGB", (25, 10), "red")
        rec = rec_input(img, cfg()["rec"])
        self.assertEqual(rec.shape, (3, 48, 320))
        np.testing.assert_allclose(rec[:, 0, 0], [-1, -1, 1])
        np.testing.assert_allclose(rec[:, :, 120:], 0)
        probs = np.eye(3)[[0, 1, 1, 0, 1, 2, 2]]
        self.assertEqual(decode_ctc(probs, ["", "8", "0"]), ("880", 1.))
        with self.assertRaises(ValueError):
            decode_ctc(probs, ["", "8"])

    def test_yolo_nms_and_letterbox(self):
        img = Image.new("RGB", (320, 160))
        det = cfg()["det"]
        data, transform = det_input(img, det["size"])
        self.assertEqual(data.shape, (3, 640, 640))
        raw = np.array([[320, 320, 320, 40, .92, .04, .05],
                        [320, 321, 320, 40, .87, .03, .05],
                        [320, 320, 320, 40, .01, .85, .05],
                        [320, 420, 320, 40, .01, .84, .05]]).T[None]
        rows = decode_yolo(raw, transform, img.size, det)
        self.assertEqual([r["row_label"] for r in rows], [LABELS[0], LABELS[1], LABELS[1]])
        self.assertEqual(rows[0]["bbox"], [80, 70, 240, 90])
