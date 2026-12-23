"""Exercise isolated synthetic sessions, never access an operator's real tasks."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import socket

from PIL import Image
import pytest

from scripts.ingest_and_split import dump_locked, load_locked, sha
from scripts.select_round import review_path
from tests.test_selection import rows, OK
from tools import review_round as rv


class MemoryStudio:
    def __init__(self, tasks):
        self.db = {
            n: dict(t, annotations=[], id=n, project=1) for n, t in enumerate(tasks, 1)
        }

    def tasks(self):
        return list(self.db.values())

    def _request(self, method, url, data=None):
        tid = int(url.split("/")[3])
        if method == "POST":
            self.db[tid]["annotations"].append(
                dict(data, id=tid, completed_by=1, was_cancelled=False)
            )
            raise RuntimeError("simulate dropped HTTP response after commit")
        return deepcopy(self.db[tid])


def fixtures(root, rd):
    records = {}
    for n in (1, 2):
        i = f"fixture-{n}"
        p = Path(f"data_assets/desensitized/{i}.png")
        (root / p).parent.mkdir(exist_ok=True, parents=True)
        Image.new("RGB", (120, 100), (n, 15, 38)).save(root / p)
        r = dict(
            image_id=i,
            path=p.as_posix(),
            image_sha256=sha((root / p).read_bytes()),
            width=120,
            height=100,
            basis="100g",
        )
        if rd != rv.TEST:
            r.update(rows=[rows()[0], rows()[0]] if n == 1 else [], model_version="R0")
            dump_locked(
                review_path(root, rd, i, "vote"),
                dict(verdicts=dict(OK, protein_row="漏框")),
            )
        records[i] = r
    alphabet = root / "dict.txt"
    alphabet.write_text(
        "\n".join(sorted(set("".join(x["text"] for x in rows())))), encoding="utf-8"
    )
    return records, alphabet


def flow(root, rd, executable=None):
    folder = root / "private"
    folder.mkdir(mode=0o700)
    rec, alphabet = fixtures(root, rd)
    tasks = rv.tasks_for(folder, rec, rd)
    with rv.exclusive(folder) as keys:
        if executable:
            with socket.socket() as sock:
                sock.bind((rv.HOST, 0))
                port = sock.getsockname()[1]
            with rv.running(folder, keys, executable, port) as cli:
                mapping = rv.sync(cli, folder, tasks, rd)
                assert rv.sync(cli, folder, tasks, rd) == mapping
                exercise(folder, root, cli, tasks, mapping, rec, rd, alphabet)
        else:
            mapping = {"review": {"ids": [1, 2], "project": 1}}
            exercise(
                folder, root, MemoryStudio(tasks), tasks, mapping, rec, rd, alphabet
            )


def exercise(folder, root, cli, tasks, mapping, rec, rd, alphabet):
    def session():
        return rv.Review(
            folder,
            root,
            cli,
            {"review": tasks},
            mapping,
            rec,
            rd,
            {i: rows() if rd != rv.TEST else [] for i in rec},
            alphabet,
        )

    s = session()
    assert not (folder / "seen").exists()
    for n in range(2):
        assert s.state()["overall"] == n and s.state()["rows"] == []
        key = s.key
        start = s.post("begin", dict(key=key, reviewer="synthetic"))
        if rd == rv.TEST:
            assert start["rows"] == start["model_rows"] == []
        else:
            assert start["cause"] == "漏框" and len(start["model_rows"]) == 2 - 2 * n
        with pytest.raises(rv.Guard):
            s.post("ready", dict(key=key))
        s.image(start["url"])
        s.post("ready", dict(key=key))
        choice = dict(
            key=key,
            main_error=start["cause"],
            rows=rows(),
            confirmed=True,
            checked=list(rv.LABELS),
            elapsed=0.001,
        )
        for change in (
            dict(checked=[]),
            dict(rows=[]),
            dict(confirmed=False),
            dict(main_error=""),
        ):
            with pytest.raises(rv.Guard):
                s.post("submit", dict(choice, **change))
        assert s.post("submit", choice)["ok"]
        with pytest.raises(rv.Guard):
            s.post("submit", choice)
        if n == 0:
            assert not (folder / "receipt.json").exists()
        s = session()
    assert s.exported and s.state()["stage"] == "done"
    assert all(len(t["annotations"]) == 1 for t in cli.tasks())
    assert load_locked(folder / "receipt.json")["rows"] == 6


@pytest.mark.parametrize("rd", ["R1", rv.TEST])
def test_reopen_and_export(tmp_path, rd):
    flow(tmp_path, rd)


if __name__ == "__main__":
    import sys

    for rd in ["R1", rv.TEST]:
        with TemporaryDirectory() as tmp:
            flow(Path(tmp).resolve(), rd, sys.argv[1])
            print("Synthetic service roundtrip", rd, flush=True)


def test_independent_test_truth(tmp_path):
    """A synthetic 48-item split can be sealed without model predictions."""
    from scripts.ingest_and_split import ingest
    from tests.test_off_rounds import fixture, _sheet
    from scripts.export_snapshot import roster, load_truth

    images = fixture(20)
    for n, row in enumerate(images):
        Image.new("RGB", (120, 100), (n, 25, 40)).save(tmp_path / row["file"])
    root = tmp_path / "test-synthetic"
    ingest(root, _sheet(tmp_path, images))
    rec = roster(root, rv.TEST)
    assert len(rec) == 48
    folder = tmp_path / "isolated"
    folder.mkdir()
    tasks = rv.tasks_for(folder, rec, rv.TEST)
    assert not any(t.get("predictions") for t in tasks)
    cli = MemoryStudio(tasks)
    project = {"review": {"ids": list(cli.db), "project": 1}}
    s = rv.Review(folder, root, cli, {"review": tasks}, project, rec, rv.TEST, {}, None)
    for _ in tasks:
        key = s.key
        reply = s.post("begin", dict(key=key, reviewer="synthetic"))
        assert not reply["rows"] and not reply["model_rows"]
        s.image(reply["url"])
        s.post("ready", dict(key=key))
        s.post(
            "submit",
            dict(
                key=key,
                main_error="未判定",
                rows=rows(),
                confirmed=True,
                checked=list(rv.LABELS),
                elapsed=0.001,
            ),
        )
    assert s.exported
    rv.seal_test(root, folder, rec, None)
    with pytest.raises(ValueError, match="终局"):
        load_truth(root, rv.TEST)
    truth = load_locked(root / "data_assets/ground_truth_eval/locked_test.json")
    assert len(truth) == 48 and all(len(r["rows"]) == 3 for r in truth)
