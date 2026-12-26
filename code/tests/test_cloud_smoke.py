"""只检查门禁、合成素材和回执约束，完全不运行训练或导入训练框架。"""
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from scripts import cloud_smoke


CODE = Path(__file__).resolve().parents[1]
REPO = CODE.parent


def test_no_local_execution_or_framework_import():
    result = subprocess.run(
        [sys.executable, "-BS", "-m", "scripts.cloud_smoke"], cwd=CODE, env={},
        text=True, capture_output=True,
    )
    assert result.returncode and "CloudStudio" in result.stderr
    assert "ModuleNotFoundError" not in result.stderr


def test_explicit_permission_checked_first(monkeypatch):
    def deny(*, train):
        assert train is True
        raise RuntimeError("blocked")
    monkeypatch.setattr(cloud_smoke, "require_cloud", deny)
    monkeypatch.setattr(sys, "argv", ["scripts.cloud_smoke"])
    with pytest.raises(RuntimeError, match="blocked"):
        cloud_smoke.main()


def test_synthetic_batch_has_three_rows(tmp_path):
    pairs, lines = cloud_smoke._synthetic(tmp_path)
    assert len(pairs) == 1 and pairs[0][0].size == (640, 640)
    assert len(lines) == 3 and all(im.size == (480, 64) for im, _ in lines)
    path = pairs[0][1]
    assert path.parent == tmp_path
    assert [row.split()[0] for row in path.read_text().splitlines()] == ["0", "1", "2"]


def test_two_finite_losses_only(tmp_path):
    path = tmp_path / "loss"
    det = {"step": 1, "model": "det", "loss": 7.0}
    rec = {"step": 1, "model": "rec", "loss": 0.5}

    def parse(*rows):
        path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
        return cloud_smoke._losses(path)

    assert parse(det, rec) == {"det": 7, "rec": 0.5}
    for rows in ((det,), (det, det, rec), (det, dict(rec, step=2)), (det, dict(rec, loss=math.nan))):
        with pytest.raises(ValueError):
            parse(*rows)


def test_weight_delta_with_array_standins():
    class Tensor:
        shape = (1, 1)
        def __init__(self, value):
            self.value = value

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return np.array([[self.value]])

    class Model:
        def named_parameters(self):
            return [("layer", Tensor(0.25))]

    assert cloud_smoke._delta(Model(), {"layer": Tensor(0.5)})["max_abs_update"] == 0.25
    for invalid in (0.25, math.nan, math.inf):
        with pytest.raises(ValueError):
            cloud_smoke._delta(Model(), {"layer": Tensor(invalid)})


def test_published_report_is_the_verified_original():
    raw = (REPO / "results/checks/cloud_smoke_20261223.json").read_bytes().replace(b"\r\n", b"\n")
    assert sha256(raw).hexdigest() == "8d58ec77c5f9438dea94b731dd6eb44014862c2c9ebcc98d41520351b0aa77f8"
    record = json.loads(raw)
    assert record["git"] == "0fbda8c3130cb6082bb5ef4fffa208ad701f5e6b"
    assert record["synthetic_only"] and record["status"] == "SYNTHETIC_GPU_STEP_OK"
    for role in ("det", "rec"):
        assert record[role]["steps"] == 1
        assert math.isfinite(record[role]["loss"]) and record[role]["max_abs_update"] > 0
