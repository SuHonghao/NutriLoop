"""在本机独立 Label Studio 复核已冻结的并集，或无预标制作终局测试真值。"""

from __future__ import annotations
import argparse, fcntl, io, json, math, os, secrets, signal, socket, subprocess, sys, threading, time
from contextlib import contextmanager
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import build_opener, ProxyHandler
from xml.etree import ElementTree as ET
from PIL import Image

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parent))
from scripts.ingest_and_split import dump_locked, load_locked, sha
from scripts.ls_live_check import settings, shutdown
from scripts.ls_api_client import LSClient, _NoRedirect, matches, send_once, build_task
from scripts.ls_projects import list_projects, TEMPLATE
from scripts.export_snapshot import (
    CAUSES,
    LABELS,
    parse_rows,
    annotation_digest,
    roster,
    approve,
    publish,
)
from scripts.select_round import load_union, review_path, checks
from core.inference import alphabet

HOST = "127.0.0.1"
PORT = 18766
LS_PORT = 8087
DICTIONARY_SHA = "a1c84d9bdb9ab29043c58896224d32941783eb821629618416dcb08f12886492"
TEST = "locked_test"
GUIDE = {
    "F041": "包装倾斜，请检查靠近邻行的边界。",
    "F060": "行距小，检查右侧百分比和行框。",
    "F098": "钠字紧贴左缘，请检查框是否完整。",
    "F100": "能量单位按原印大写 KJ 录入。",
    "F156": "瓶面弯曲，请放大检查三行的两端。",
    "F175": "行距小，注意不要包含邻行数字。",
    "F201": "原图为每 100 毫升，首遍选了每 100 克。请核对表头，原判断会保留。",
    "F258": "行距小，留意相邻行边界。",
    "F307": "包装有反光，请放大核对能量行。",
    "F338": "留意水平框内的相邻笔画。",
    "F393": "中英文并排，请核对行名与数字，尤其是钠行。",
}


class Guard(ValueError):
    pass


def check(test, message):
    if not test:
        raise Guard(message)


def pinned(path, obj):
    if path.exists():
        check(
            not path.is_symlink() and load_locked(path) == obj,
            "已存档资料与本次内容不一致，保留原记录。",
        )
    else:
        dump_locked(path, obj)


def keyring(folder):
    file = folder / "keys.json"
    if not file.exists():
        check(not (folder / "state").exists(), "本机凭证缺失，未重置账号。")
        with file.open("x") as f:
            json.dump(
                {
                    "user": secrets.token_hex(12) + "@example.invalid",
                    "pw": secrets.token_urlsafe(32),
                    "api": secrets.token_hex(20),
                    "asset": secrets.token_urlsafe(40),
                },
                f,
            )
    check(
        file.stat().st_mode & 0o077 == 0 and not file.is_symlink(),
        "私有访问文件权限异常。",
    )
    return json.loads(file.read_text())


@contextmanager
def exclusive(folder):
    os.umask(0o077)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    check(
        folder.resolve() == folder and folder.stat().st_mode & 0o077 == 0,
        "工作目录权限异常。",
    )
    with (folder / "session.lock").open("a") as guard:
        try:
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise Guard("已有单人标注窗口运行。请回到原窗口继续。")
        yield keyring(folder)


@contextmanager
def running(folder, keys, executable, port=LS_PORT):
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((HOST, port))
        except OSError:
            raise Guard("本机 8087 已被占用，请先关闭旧标注窗口。")
    cli = LSClient(f"http://{HOST}:{port}", None, keys["api"], timeout=15)
    cli._opener = build_opener(ProxyHandler({}), _NoRedirect())
    env = settings(folder, keys["api"])
    env.update(
        LABEL_STUDIO_USERNAME=keys["user"],
        LABEL_STUDIO_PASSWORD=keys["pw"],
        LABEL_STUDIO_DISABLE_SIGNUP="true",
        LABEL_STUDIO_DISABLE_SIGNUP_WITHOUT_LINK="true",
    )
    cmd = [
        str(executable),
        "start",
        "--no-browser",
        "--internal-host",
        HOST,
        "--port",
        str(port),
        "--data-dir",
        str(folder / "state"),
        "--log-level",
        "ERROR",
        "--enable-legacy-api-token",
    ]
    proc = subprocess.Popen(
        cmd,
        env=env,
        cwd=folder,
        start_new_session=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        stop = time.monotonic() + 140
        while time.monotonic() < stop:
            check(proc.poll() is None, "本机 Label Studio 启动失败。")
            try:
                list(list_projects(cli))
                break
            except RuntimeError as e:
                check(
                    getattr(e.__cause__, "code", 0) not in (401, 403),
                    "专用标注账号未能登录。",
                )
                time.sleep(0.45)
        else:
            raise Guard("本机标注服务启动超时。")
        yield cli
    finally:
        shutdown(proc)


def submitted(task):
    return [
        a
        for a in task["annotations"]
        if a.get("id")
        and a.get("was_cancelled") is False
        and a.get("completed_by")
        and not a.get("is_draft")
        and not a.get("skipped")
    ]


def project(cli, folder, TITLE):
    version = cli._request("GET", "/api/version/").get("release", "").split("+")[0]
    check(version == "1.23.2", "Label Studio 版本与已验证版本不一致。")
    template = TEMPLATE.read_text()
    desc = TITLE + " / " + sha(template.encode())[:16]
    history = folder / "project.json"
    items = list(list_projects(cli))
    if not items:
        check(not history.exists(), "本机原反馈项目丢失，未重建。")
        items = [
            cli._request(
                "POST",
                "/api/projects/",
                dict(
                    title=TITLE,
                    description=desc,
                    label_config=template,
                    show_collab_predictions=True,
                ),
            )
        ]
    check(
        len(items) == 1 and items[0]["title"] == TITLE, "反馈专用实例中存在其他项目。"
    )
    cli.project = pid = int(items[0]["id"])
    saved = cli._request("GET", f"/api/projects/{pid}/")
    check(
        saved["description"] == desc
        and ET.canonicalize(saved["label_config"], strip_text=True)
        == ET.canonicalize(template, strip_text=True),
        "反馈项目来源或标签模板不一致。",
    )
    pinned(
        history,
        dict(
            title=TITLE,
            project=pid,
            template_sha256=sha(template.encode()),
            version=version,
        ),
    )


def now():
    return datetime.now(timezone.utc).isoformat()


def rows_of(result, w, h):
    # Keep missing cold predictions missing. Do not disclose the later corrected proposals.
    texts = {r["id"]: r["value"]["text"][0] for r in result if r["type"] == "textarea"}
    rows = []
    for r in result:
        if r["type"] != "rectanglelabels":
            continue
        v = r["value"]
        box = [
            round(w * v["x"] / 100),
            round(h * v["y"] / 100),
            round(w * (v["x"] + v["width"]) / 100),
            round(h * (v["y"] + v["height"]) / 100),
        ]
        rows.append(
            dict(bbox=box, row_label=v["rectanglelabels"][0], text=texts[r["id"]])
        )
    check(
        len(rows) * 2 == len(result)
        and len({r["row_label"] for r in rows}) == len(rows),
        "原始预测结构异常。",
    )
    return rows


def build_result(data, record, stage, rows, dictionary):
    check(
        type(rows) == list and 1 <= len(rows) <= 3, "请至少提交一条已画框并转录的行。"
    )
    clean = {}
    for row in rows:
        check(type(row) == dict, "行格式异常。")
        label = row.get("row_label")
        text = row.get("text")
        box = row.get("bbox")
        check(label in LABELS and label not in clean, "行名重复或不符合要求。")
        check(
            isinstance(text, str)
            and 0 < len(text.strip()) <= 200
            and text.isprintable(),
            "每个框须配一条非空单行文字。",
        )
        check(
            type(box) == list
            and len(box) == 4
            and all(type(c) == int for c in box)
            and 0 <= box[0] < box[2] <= record["width"]
            and 0 <= box[1] < box[3] <= record["height"],
            "请检查框的位置。",
        )
        if stage == "review":
            bad = set(text.strip()) - set(alphabet(dictionary))
            check(
                not bad,
                "有训练字典未收录的字符，请核对原图和输入法。" + "".join(sorted(bad)),
            )
        clean[label] = dict(row_label=label, bbox=box, text=text.strip())
    final = stage in ("validation", "review")
    if final:
        check(len(clean) == 3, "需要核对完整的三行。")
    ordered = [clean[k] for k in LABELS if k in clean]
    result = build_task(
        data["image"],
        data["image_id"],
        data["external_id"],
        "user-input",
        ordered,
        record["width"],
        record["height"],
    )["predictions"][0]["result"]
    if final:
        parse_rows(result, record["width"], record["height"])
    check(
        ordered == rows_of(result, record["width"], record["height"]),
        "像素框换算出错。",
    )
    return result


class Session:
    def __init__(self, folder, root, cli, inputs, mapping, records):
        self.folder, self.root, self.cli = folder, root, cli
        self.records = records
        self.queue = [
            (s, n + 1, len(tasks), t, mapping[s]["project"], mapping[s]["ids"][n])
            for s, tasks in inputs.items()
            for n, t in enumerate(tasks)
        ]
        self.entries = []
        self.active = self.started = None
        self.key = secrets.token_urlsafe(26)
        self.name = ""
        identity = folder / "operator.json"
        if identity.exists():
            self.name = load_locked(identity)["reviewer"]
        self.restore()

    def files(self, tid):
        return tuple(
            self.folder / d / f"{tid}.json" for d in ("seen", "sent", "entries")
        )

    def get_task(self, pid, tid, expected):
        self.cli.project = pid
        t = self.cli._request("GET", f"/api/tasks/{tid}/")
        check(
            t["id"] == tid and int(t["project"]) == pid and matches(t, expected),
            "标注平台的任务已变化。",
        )
        return t

    def save(self, item, task, request):
        stage, n, _, expected, pid, tid = item
        _, _, path = self.files(tid)
        check(
            len(task["annotations"]) == len(submitted(task)) == 1,
            "需要唯一有效的人工提交。",
        )
        ann = submitted(task)[0]
        i = expected["data"]["image_id"]
        check(
            request["confirmed"] is True
            and request["stage"] == stage
            and request["image_id"] == i
            and request["task_id"] == tid
            and request["reviewer"] == self.name
            and request["project_id"] == pid
            and request["result"] == ann["result"]
            and task["id"] == tid
            and matches(task, expected),
            "人工提交与平台回读不一致。",
        )
        if stage in ("review", "validation"):
            r = self.records[i]
            parse_rows(ann["result"], r["width"], r["height"])
        entry = dict(request, annotation_id=ann["id"], task=task)
        if path.exists():
            prior = load_locked(path)
            check(
                all(prior[k] == v for k, v in entry.items() if k != "task")
                and prior["task"]["annotations"] == task["annotations"]
                and matches(prior["task"], expected),
                "平台回复与首份留档不符。",
            )
            entry = prior
        else:
            pinned(path, entry)
        self.entries.append(entry)

    def restore(self):
        tasks = {}
        for pid in dict.fromkeys(item[4] for item in self.queue):
            self.cli.project = pid
            for t in self.cli.tasks():
                tasks[t["id"]] = t
        for j, item in enumerate(self.queue):
            stage, n, _, expected, pid, tid = item
            seen, sent, entry = self.files(tid)
            task = tasks[tid]
            check(matches(task, expected), "原始任务不符。")
            if sent.exists():
                check(
                    j == len(self.entries) and seen.exists(), "人工确认记录顺序异常。"
                )
                # A failed network reply may follow a successful POST. Only read back, never auto-submit.
                check(
                    task["annotations"],
                    "上次提交尚未在平台查到，已保留确认记录。请先对账。",
                )
                self.save(item, self.get_task(pid, tid, expected), load_locked(sent))
            else:
                check(
                    not entry.exists() and not task["annotations"],
                    "发现未纳入本次复核的提交，请先对账。",
                )
                check(
                    not seen.exists() or j == len(self.entries),
                    "后序图像已有提前访问记录。",
                )

    def base_state(self):
        j = len(self.entries)
        info = dict(
            count=len(self.queue), overall=j, reviewer=self.name, key=self.key, rows=[]
        )
        if j == len(self.queue):
            return dict(info, stage="done")
        stage, n, total, t, _, tid = self.queue[j]
        i = t["data"]["image_id"]
        r = self.records[i]
        return dict(
            info,
            stage=stage,
            index=n,
            total=total,
            image_id=i,
            width=r["width"],
            height=r["height"],
            basis=r["basis"],
            interrupted=self.files(tid)[0].exists(),
        )

    def image(self, url):
        check(self.active and url == self.active["url"], "当前没有可读取的图片。")
        r = self.records[self.active["image_id"]]
        p = self.root / r["path"]
        check(p.resolve() == p and p.is_file(), "图片路径异常。")
        raw = p.read_bytes()
        check(sha(raw) == r["image_sha256"], "图片与冻结摘要不符。")
        self.active["loaded"] = True
        return raw

    def export_all(self):
        check(len(self.entries) == len(self.queue), "全部任务提交后才可导出。")
        for stage in dict.fromkeys(it[0] for it in self.queue):
            entries = [e for e in self.entries if e["stage"] == stage]
            self.cli.project = entries[0]["project_id"]
            byid = {t["id"]: t for t in self.cli.tasks()}
            check(len(byid) == len(entries), "导出任务数异常。")
            for e in entries:
                row = byid[e["task_id"]]
                (ann,) = submitted(row)
                check(
                    ann["id"] == e["annotation_id"]
                    and ann["result"] == e["result"]
                    and row["data"] == e["task"]["data"]
                    and len(row["annotations"]) == 1,
                    "导出记录与人工确认不一致。",
                )
            pinned(
                self.folder / "exports" / f"{stage}.json", [e["task"] for e in entries]
            )
        return self.entries


class Review(Session):
    def __init__(
        self, folder, root, cli, inputs, mapping, records, rd, drafts, dictionary
    ):
        self.rd, self.drafts, self.dictionary = rd, drafts, dictionary
        self.finished = threading.Event()
        self.exported = False
        super().__init__(folder, root, cli, inputs, mapping, records)
        if len(self.entries) == len(self.queue):
            self.export()

    def state(self):
        check(
            len(self.entries) < len(self.queue) or self.exported,
            "导出待核验，请重启复核工具对账。",
        )
        return dict(self.base_state(), round=self.rd)

    def export(self):
        entries = self.export_all()
        keys = ("image_id", "task_id", "annotation_id", "reviewer", "main_error")
        decisions = [
            dict(
                {k: e[k] for k in keys},
                annotation_sha256=annotation_digest(e["result"]),
            )
            for e in entries
        ]
        dest = self.folder / "exports"
        pinned(dest / "review-decisions.json", decisions)
        pinned(
            self.folder / "receipt.json",
            dict(
                confirmed=True,
                round=self.rd,
                images=len(entries),
                rows=3 * len(entries),
                files={
                    name: sha((dest / name).read_bytes())
                    for name in ("review.json", "review-decisions.json")
                },
                seconds=sum(e["elapsed"] for e in entries),
                interruptions=sum(e["interrupted"] for e in entries),
            ),
        )
        self.exported = True

    def save(self, item, task, request):
        check(
            request.get("checked") == list(LABELS)
            and request.get("main_error") in CAUSES,
            "缺少逐行确认或主要错误类型。",
        )
        valid = submitted(task)
        check(
            len(valid) == 1
            and len(task.get("predictions", [])) == int(self.rd != TEST),
            "平台缺少唯一的正式复核与原始预测。",
        )
        t = valid[0].get("lead_time")
        check(
            type(t) in (float, int)
            and math.isfinite(t)
            and t > 0
            and abs(t - request["elapsed"]) < 0.001,
            "平台标注用时与本机确认记录不符。",
        )
        super().save(item, task, request)

    def post(self, route, payload):
        check(
            isinstance(payload, dict)
            and payload.get("key") == self.key
            and len(self.entries) < len(self.queue),
            "本次复核已结束或页面已过期。",
        )
        stage, _, _, task, pid, tid = self.queue[len(self.entries)]
        seen, sent, entry = self.files(tid)
        check(
            not sent.exists() and not entry.exists(),
            "已有人工提交记录，请重启核对平台回执。",
        )
        i = task["data"]["image_id"]
        rec = self.records[i]
        if route == "begin":
            name = payload.get("reviewer")
            check(
                type(name) == str
                and 0 < len(name.strip()) <= 48
                and name.strip().isprintable()
                and name.strip()[0] not in "=+-@",
                "请填写本人固定使用的姓名或代号。",
            )
            name = name.strip()
            check(not self.name or self.name == name, "请沿用本次复核的代号。")
            pinned(self.folder / "operator.json", dict(reviewer=name))
            self.name = name
            interrupted = seen.exists()
            if not interrupted:
                pinned(seen, dict(image_id=i, task_id=tid, first_open=now()))
            self.active = dict(
                url="image/" + secrets.token_urlsafe(24),
                image_id=i,
                interrupted=interrupted,
                loaded=False,
            )
            self.started = None
            if self.rd == TEST:
                return dict(
                    url=self.active["url"],
                    rows=[],
                    model_rows=[],
                    feedback=[],
                    cause="未判定",
                )
            votes = load_locked(review_path(self.root, self.rd, i, "vote"))["verdicts"]
            cause = next((k for k in CAUSES[:5] if k in votes.values()), "无错误")
            model = [
                {k: r[k] for k in ("row_label", "text", "bbox")} for r in rec["rows"]
            ]
            first = "　".join(
                f"{name} {votes[k]}"
                for name, k in zip(["能量", "蛋白质", "钠"], LABELS)
            )
            return dict(
                url=self.active["url"],
                rows=self.drafts[i],
                model_rows=model,
                feedback=[],
                first=first,
                cause=cause,
                note=GUIDE.get(i, "") if self.rd == "R1" else "",
            )
        check(self.active and self.active["loaded"], "请先加载本张图片。")
        if route == "ready":
            check(self.started is None, "已开始计时，请勿重复打开。")
            self.started = (time.monotonic(), now())
            return dict(ok=True)
        check(
            route == "submit"
            and self.active
            and self.active["loaded"]
            and self.started
            and payload.get("confirmed") is True
            and payload.get("checked") == list(LABELS),
            "请按原图核对三行框和文字后提交。",
        )
        cause = payload.get("main_error")
        check(
            cause in CAUSES and (self.rd != TEST or cause == "未判定"),
            "请选择主要错误类型。",
        )
        elapsed = payload.get("elapsed")
        duration = time.monotonic() - self.started[0]
        check(
            type(elapsed) in (float, int)
            and math.isfinite(elapsed)
            and 0 < elapsed <= duration + 1,
            "用时异常，请刷新。",
        )
        result = build_result(
            task["data"],
            rec,
            "validation" if self.rd == TEST else stage,
            payload.get("rows"),
            self.dictionary,
        )
        check(
            not self.get_task(pid, tid, task)["annotations"],
            "平台已有同一任务的提交，请先对账。",
        )
        picture(self.root, rec)
        request = dict(
            stage=stage,
            image_id=i,
            task_id=tid,
            project_id=pid,
            reviewer=self.name,
            confirmed=True,
            checked=list(LABELS),
            main_error=cause,
            result=result,
            ready_at=self.started[1],
            submitted_at=now(),
            elapsed=elapsed,
            server_elapsed=duration,
            interrupted=self.active["interrupted"] or abs(duration - elapsed) > 3,
        )
        pinned(sent, request)
        try:
            self.cli._request(
                "POST",
                f"/api/tasks/{tid}/annotations/",
                dict(result=result, lead_time=elapsed),
            )
        except RuntimeError:
            pass  # Ambiguous delivery only permits readback.
        self.save(self.queue[len(self.entries)], self.get_task(pid, tid, task), request)
        self.active = self.started = None
        self.key = secrets.token_urlsafe(26)
        if len(self.entries) == len(self.queue):
            self.export()
        return dict(ok=True)


def picture(root, rec):
    path = root / rec["path"]
    check(
        rec["path"] == "data_assets/desensitized/" + rec["image_id"] + ".png"
        and path.resolve() == path,
        "图片路径异常",
    )
    data = path.read_bytes()
    check(sha(data) == rec["image_sha256"], "归正图片摘要不符")
    with Image.open(io.BytesIO(data)) as im:
        check(
            im.format == "PNG" and im.size == (rec["width"], rec["height"]),
            "图片尺寸异常",
        )
    return data


def prepare(root, rd):
    dictionary = root / "vendor/PaddleOCR/ppocr/utils/ppocr_keys_v1.txt"
    check(sha(dictionary.read_bytes()) == DICTIONARY_SHA, "字典变化")
    if rd == TEST:
        check(
            not (root / "data_assets/ground_truth_eval/locked_test.json").exists(),
            "测试真值已存在，禁止重做。",
        )
        records = roster(root, TEST)
        check(len(records) == 48, "测试配额不符。")
        drafts = {i: [] for i in records}
    else:
        records = {rec["image_id"]: rec for rec in load_union(root, rd)}
        if rd == "R1":
            drafts = load_locked(root / "scratch/R1/ai_drafts.json")
            check(set(records) == set(drafts) and len(drafts) == 27, "草稿和并集不一致")
        else:
            drafts = {}
            for i, rec in records.items():
                # 每个类别最多一条可编辑初稿。全部原始重复框仍可切换查看。
                drafts[i] = []
                for label in LABELS:
                    candidates = [r for r in rec["rows"] if r["row_label"] == label]
                    if not candidates:
                        continue
                    row = max(candidates, key=lambda v: v.get("det_conf") or 0)
                    box = [round(v) for v in row["bbox"]]
                    if box[0] < box[2] and box[1] < box[3]:
                        drafts[i].append(
                            dict(row_label=label, bbox=box, text=row["text"] or "")
                        )
    for i, rec in records.items():
        picture(root, rec)
        if rd == "R1":
            data = dict(
                image_id=i,
                external_id=rec["image_sha256"] + "_R0",
                image="http://127.0.0.1/",
            )
            build_result(data, rec, "review", drafts[i], dictionary)
            for row in checks(drafts[i], rec["basis"], dict(det=0.5, rec=0.5)).values():
                check(
                    all(row[k] is not None for k in ("value", "unit", "percent")),
                    "草稿字段不完整",
                )
    return records, drafts, dictionary


def tasks_for(folder, records, rd):
    path = folder / "raw_inputs.json"
    old = load_locked(path) if path.exists() else []
    check(not old or len(old) == len(records), "旧项目数量不符")
    tasks = []
    for n, (i, rec) in enumerate(records.items()):
        suffix = rec.get("model_version", TEST)
        link = "http://" + HOST + ":" + str(PORT) + "/api/images/"
        image = old[n]["data"]["image"] if old else link + secrets.token_hex(16)
        check(
            image.startswith(link)
            and all(c in "0123456789abcdef" for c in image[len(link) :])
            and len(image) == len(link) + 32,
            "只允许专用本机取图链接",
        )
        if rd == TEST:
            task = dict(
                data=dict(
                    image=image,
                    external_id=rec["image_sha256"] + "_" + TEST,
                    image_id=i,
                )
            )
        else:
            task = build_task(
                image,
                i,
                rec["image_sha256"] + "_" + suffix,
                suffix,
                rec["rows"],
                rec["width"],
                rec["height"],
            )
        tasks.append(task)
    pinned(path, tasks)
    return tasks


def sync(cli, folder, tasks, rd):
    project(cli, folder, "NutriLoop-" + rd + "-Union-Review")
    check(send_once(cli, folder, tasks) == len(tasks), "未完成对账，请核对平台任务。")
    entries = list(cli.tasks())
    indexed = {t["data"]["external_id"]: t for t in entries}
    check(len(entries) == len(indexed) == len(tasks), "任务数量不符")
    ids = []
    for expect in tasks:
        t = indexed[expect["data"]["external_id"]]
        check(
            matches(t, expect) and len(t.get("predictions", [])) == int(rd != TEST),
            "原始预测不符。",
        )
        ids.append(t["id"])
    mapping = {"review": dict(ids=ids, project=cli.project)}
    pinned(folder / "tasks.json", mapping)
    return mapping


@contextmanager
def web(root, endpoints, port=PORT, ls_port=LS_PORT):
    prefix = "/review/"
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, data, kind="application/json", asset=False):
            if kind == "application/json":
                data = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(status)
            self.send_header(
                "Content-Type",
                kind if kind == "image/png" else kind + "; charset=utf-8",
            )
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; img-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
            )
            if asset:
                self.send_header(
                    "Access-Control-Allow-Origin", f"http://{HOST}:{ls_port}"
                )
            self.end_headers()
            self.wfile.write(data)

        def handle_req(self):
            if self.headers.get("Host") != host:
                return self.reply(404, {})
            try:
                if self.command == "GET" and self.path in endpoints:
                    if self.headers.get("Origin") not in (
                        None,
                        base,
                        f"http://{HOST}:{ls_port}",
                    ):
                        return self.reply(403, {})
                    return self.reply(
                        200, picture(root, endpoints[self.path]), "image/png", True
                    )
                if not self.path.startswith(prefix):
                    return self.reply(404, {})
                path = self.path[len(prefix) :]
                with lock:
                    s = server.review
                    if s is None:
                        return self.reply(503, {})
                    if self.command == "GET":
                        if not path:
                            return self.reply(
                                200, (HERE / "review.html").read_bytes(), "text/html"
                            )
                        if path == "state":
                            self.reply(200, s.state())
                            if s.exported:
                                s.finished.set()
                            return
                        if path.startswith("image/"):
                            return self.reply(200, s.image(path), "image/png")
                    if (
                        self.command == "POST"
                        and path in ("begin", "ready", "submit")
                        and self.headers.get("Origin") == base
                        and self.headers.get_content_type() == "application/json"
                    ):
                        size = int(self.headers.get("Content-Length", 0))
                        check(0 < size < 65536, "请求长度异常。")
                        response = s.post(path, json.loads(self.rfile.read(size)))
                        if s.exported:
                            print(
                                "人工提交已回读，标注时间已核验，复核文件已导出。",
                                flush=True,
                            )
                            s.finished.set()
                        return self.reply(200, response)
                    return self.reply(403, dict(error="请使用本次启动的专用页面。"))
            except (BrokenPipeError, ConnectionError):
                pass
            except Guard as e:
                self.reply(409, dict(error=str(e)))
            except Exception as e:
                print("请求未完成", type(e).__name__, flush=True)
                self.reply(
                    409, dict(error="本机同步未完成，请保留已有记录并重启对账。")
                )

        do_GET = do_POST = handle_req

    with ThreadingHTTPServer((HOST, port), Handler) as server:
        server.review = None
        host = f"{HOST}:{server.server_port}"
        base = f"http://{host}"
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            yield server, base, base + prefix
        finally:
            server.shutdown()
            t.join(3)
            with lock:
                pass


def seal_test(root, folder, records, dictionary):
    receipt = load_locked(folder / "receipt.json")
    check(
        receipt["confirmed"] is True
        and receipt["round"] == TEST
        and receipt["images"] == 48
        and receipt["rows"] == 144,
        "独立标注未完成",
    )

    def read(name):
        path = folder / "exports" / name
        check(sha(path.read_bytes()) == receipt["files"][name], "导出内容与回执不符")
        return load_locked(path)

    tasks, decisions = read("review.json"), read("review-decisions.json")
    check(
        len(tasks) == len(decisions) == 48
        and set(records) == {t["data"]["image_id"] for t in tasks},
        "测试数量不符",
    )
    for t, d in zip(tasks, decisions):
        item = load_locked(folder / "entries" / f"{t['id']}.json")
        (a,) = submitted(t)
        check(
            item["task"] == t
            and not t.get("predictions")
            and item["confirmed"] is True
            and item["checked"] == list(LABELS)
            and d["main_error"] == "未判定"
            and a["id"] == d["annotation_id"]
            and item["result"] == a["result"]
            and d["annotation_sha256"] == annotation_digest(a["result"]),
            "测试标注或无预测要求未通过",
        )
    check(approve(root, tasks, decisions) == 48, "独立标注登记不完整。")
    publish(root, TEST, tasks)
    print("测试真值 48 张 144 行已封存。请勿打开或用于调参。")


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--round", choices=["R1", "R2", "R3", TEST], required=True)
    p.add_argument("--review-dir", required=True, type=Path)
    p.add_argument("--label-studio", default="label-studio")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--serve", action="store_true")
    group.add_argument(
        "--check", action="store_true", help="核对平台与图片服务，不启动计时"
    )
    group.add_argument("--seal-test", action="store_true")
    args = p.parse_args()
    root, folder, rd = args.root.resolve(), args.review_dir.resolve(), args.round
    check(
        not folder.is_relative_to(root) and not folder.is_relative_to(HERE.parent),
        "复核目录必须单独放在仓库和正式目录以外。",
    )
    if rd != TEST:
        check(
            not (root / f"data_assets/selections/{rd}_labor.json").exists(),
            "本轮已发布，禁止重复标注。",
        )
    records, drafts, dictionary = prepare(root, rd)
    if args.seal_test:
        check(rd == TEST, "仅可封存独立测试集")
        return seal_test(root, folder, records, dictionary)
    print(f"{rd} 共 {len(records)} 张，已核对冻结图片及任务。", flush=True)
    if not (args.serve or args.check):
        return
    with exclusive(folder) as keys:
        tasks = tasks_for(folder, records, rd)
        endpoints = {
            t["data"]["image"].split(":" + str(PORT))[-1]: records[
                t["data"]["image_id"]
            ]
            for t in tasks
        }
        check(len(endpoints) == len(tasks), "图片链接重复")
        with web(root, endpoints) as (server, base, url), running(
            folder,
            keys,
            (
                os.path.abspath(args.label_studio)
                if "/" in args.label_studio
                else args.label_studio
            ),
        ) as cli:
            mapping = sync(cli, folder, tasks, rd)
            app = Review(
                folder,
                root,
                cli,
                {"review": tasks},
                mapping,
                records,
                rd,
                drafts,
                dictionary,
            )
            server.review = app
            opener = build_opener(ProxyHandler({}), _NoRedirect())
            for path, rec in endpoints.items():
                with opener.open(base + path, timeout=15) as response:
                    check(sha(response.read()) == rec["image_sha256"], "标注取图失败")
            with opener.open(url, timeout=10) as response:
                check(
                    response.read() == (HERE / "review.html").read_bytes(), "复核页异常"
                )
            with opener.open(url + "state", timeout=10) as response:
                check(json.load(response) == app.state(), "复核页状态错误")
            print(
                f"平台与图片服务核验通过，已完成 {len(app.entries)}/{len(records)}。",
                flush=True,
            )
            if args.check or app.exported:
                return
            print("请在本机浏览器打开 " + url + " 并保留此窗口。", flush=True)
            while not app.finished.wait(1):
                pass
            time.sleep(6)


if __name__ == "__main__":
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: sys.exit(1))
    try:
        main()
    except KeyboardInterrupt:
        print("已停止，原有确认记录保留。")
    except (ValueError, OSError, RuntimeError) as e:
        raise SystemExit(str(e))
