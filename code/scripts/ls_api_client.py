"""Label Studio API。业务记录在本项目保存，此处只收发公开 HTTP 接口。"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from scripts.export_snapshot import LABELS
from scripts.ingest_and_split import dump_locked, load_locked, sha


def _http_url(url):
    obj = urlsplit(url)
    if (obj.scheme not in ("http", "https") or not obj.hostname or obj.username is not None
            or obj.password is not None or obj.fragment or any(c.isspace() for c in url)):
        raise ValueError("需要不含凭据、空白字符和锚点的 HTTP(S) 地址")
    return obj


def _number(v):
    n = float(v)
    if not math.isfinite(n):
        raise ValueError("坐标和置信度都须为有限数值")
    return n


def _fraction(start, end, size):
    if not 0 <= start < end <= size:
        raise ValueError("预测框须在脱敏整图范围内")
    start = start * 100 / size
    return start, min(end * 100 / size - start, 100 - start)


def build_task(image_url, image_id, external_id, model_version, rows, width, height):
    """将原图像素框转成 LS 百分比框。缺行不补，重复类别按不同区域保留。"""
    _http_url(image_url)
    if not all((image_id, external_id, model_version)) or min(width, height) <= 0:
        raise ValueError("任务缺少标识、模型版本或有效图像尺寸")
    result, scores = [], []
    for idx, row in enumerate(rows):
        label = row["row_label"]
        if label not in LABELS:
            raise ValueError(f"非目标类别 {label}")
        x1, y1, x2, y2 = map(_number, row["bbox"])
        x, w = _fraction(x1, x2, width)
        y, h = _fraction(y1, y2, height)
        common = dict(id=f"nutri{idx:04d}", original_width=width, original_height=height,
                      image_rotation=0, to_name="image")
        values = [_number(row[k]) for k in ("det_conf", "rec_conf") if row.get(k) is not None]
        if values:
            scores.append(min(values))
        result.append(dict(common, from_name="row_label", type="rectanglelabels",
                           value=dict(x=x, y=y, width=w, height=h, rotation=0, rectanglelabels=[label])))
        result.append(dict(common, from_name="transcription", type="textarea",
                           value={"text": [row.get("text") or ""]}))
    prediction = {"result": result, "model_version": model_version}
    if scores:
        prediction["score"] = sum(scores) / len(scores)
    return {"data": {"image": image_url, "external_id": external_id, "image_id": image_id},
            "predictions": [prediction]}


def _canonical(items):
    """忽略服务器追加的元数据和结果顺序，保留区域配对、类别、角度、图像尺寸、原文及几何。"""
    if not isinstance(items, list):
        raise ValueError("预测结果须为列表")
    out = []
    for entry in items:
        v, t = entry["value"], entry["type"]
        if t == "rectanglelabels":
            content = (tuple(v["rectanglelabels"]), round(_number(v.get("rotation", 0)), 7),
                       tuple(round(_number(v[k]), 7) for k in ("x", "y", "width", "height")),
                       entry["original_width"], entry["original_height"], entry.get("image_rotation", 0))
        elif t == "textarea":
            content = tuple(v["text"])
        else:
            raise ValueError("未注册的预测控件")
        out.append((entry["id"], t, entry["from_name"], entry["to_name"], content))
    return sorted(out)


def matches(task, expected):
    """仅当可定位到唯一的原始模型预测且内容相符时，才承认外部任务已同步。"""
    try:
        if not task.get("id") or any(task["data"].get(k) != value for k, value in expected["data"].items()):
            return False
        if not expected.get("predictions"):
            return not task.get("predictions")
        for ref in expected["predictions"]:
            possible = [p for p in task.get("predictions", [])
                        if p.get("model_version") == ref["model_version"]]
            if len(possible) != 1 or _canonical(possible[0]["result"]) != _canonical(ref["result"]):
                return False
        return True
    except (KeyError, TypeError, ValueError, AttributeError):
        return False


class _NoRedirect(HTTPRedirectHandler):
    # 不将 Authorization 转发到由响应控制的地址。
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class LSClient:
    """小项目使用带分页的公开任务列表逐项核对，不依赖内部数据库及浏览器视图。"""
    def __init__(self, url, project_id, token, auth="Token", timeout=12):
        if _http_url(url).query or auth not in ("Token", "Bearer", "PAT") or not token:
            raise ValueError("LS_URL、LS_AUTH 或 LS_TOKEN 取值无效")
        if any(c.isspace() for c in token):
            raise ValueError("LS_TOKEN 不得含空白字符")
        self.url = url.rstrip("/")
        self.project = int(project_id) if project_id else None
        if self.project is not None and self.project <= 0:
            raise ValueError("LS_PROJECT_ID 必须为正整数")
        self._refresh = token if auth == "PAT" else None
        self._next_refresh = 0
        self.authorization = None if self._refresh else f"{auth} {token}"
        self.timeout = timeout
        self._opener = build_opener(_NoRedirect())

    @classmethod
    def from_env(cls, *, create=False):
        url, project, token = (os.environ.get(k) for k in ("LS_URL", "LS_PROJECT_ID", "LS_TOKEN"))
        if not any((url, project, token)):
            return None
        if not url or not token or (not create and not project):
            raise ValueError("请配置 LS_URL、LS_PROJECT_ID 与 LS_TOKEN")
        return cls(url, project, token, os.getenv("LS_AUTH", "Token"))

    def _request(self, method, path, data=None, **params):
        # 个人访问令牌为刷新凭据，只向配置站点的专用端点提交，不写日志和磁盘。
        refreshing = path == "/api/token/refresh"
        if not refreshing and self._refresh and time.monotonic() >= self._next_refresh:
            result = self._request("POST", "/api/token/refresh", {"refresh": self._refresh})
            if not result.get("access"):
                raise RuntimeError("标注服务未返回有效的临时访问令牌")
            self.authorization = "Bearer " + result["access"]
            self._next_refresh = time.monotonic() + 120
        raw = json.dumps(data, ensure_ascii=False, allow_nan=False).encode() if data is not None else None
        uri = self.url + path + ("?" + urlencode(params) if params else "")
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if not refreshing:
            headers["Authorization"] = self.authorization
        req = Request(uri, data=raw, method=method, headers=headers)
        try:
            with self._opener.open(req, timeout=self.timeout) as response:
                data = response.read(32_000_001)
                if len(data) > 32_000_000:
                    raise ValueError("标注服务单页响应过大")
                return json.loads(data) if data else {}
        except HTTPError as exc:
            if exc.code == 401:
                self._next_refresh = 0
            raise RuntimeError(f"Label Studio {method} {path} 返回 HTTP {exc.code}") from exc
        except (TimeoutError, URLError, OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Label Studio {method} {path} 无有效响应，请先对账") from exc

    def create_project(self, title):
        config = (Path(__file__).resolve().parents[1] / "configs/label_studio.xml").read_text(encoding="utf-8")
        return self._request("POST", "/api/projects/", {"title": title, "label_config": config})

    def attach_ml(self, url):
        _http_url(url)
        return self._request("POST", "/api/ml/", {"project": self.project, "url": url.rstrip("/")})

    def tasks(self):
        """小于 page_size 不代表结束。过滤器和页面均由本地构造，不跟随远端 next 链接。"""
        seen, page = set(), 1
        while True:
            try:
                reply = self._request("GET", "/api/tasks/", fields="all", project=self.project,
                                      page=page, page_size=50, resolve_uri="false")
            except RuntimeError as exc:
                if page > 1 and isinstance(exc.__cause__, HTTPError) and exc.__cause__.code == 404:
                    return
                raise
            if isinstance(reply, list):
                tasks, total = reply, None
            else:
                tasks = reply.get("tasks", reply.get("results"))
                total = reply.get("total", reply.get("count"))
            if not isinstance(tasks, list):
                raise ValueError("标注任务页结构异常")
            if not tasks:
                return
            for task in tasks:
                if task["id"] in seen:
                    raise ValueError("列表分页重叠，请暂停并行修改后重新对账")
                if int(task.get("project", self.project)) != self.project:
                    raise ValueError("返回任务不属于当前标注项目")
                if not isinstance(task.get("data"), dict):
                    raise ValueError("无法读取任务 data，请使用项目管理者凭据")
                seen.add(task["id"])
                yield task
            if total is not None and len(seen) >= int(total):
                return
            if isinstance(reply, dict) and "next" in reply and not reply["next"]:
                return
            page += 1

    def lookup(self, external_id):
        if not external_id:
            raise ValueError("缺少 external_id")
        found = [t for t in self.tasks() if t["data"].get("external_id") == external_id]
        if not found:
            return None
        if len(found) > 1:
            raise RuntimeError("外部项目有重复 external_id，须先人工合并")
        task = found[0]
        if "predictions" not in task:
            task = self._request("GET", f"/api/tasks/{int(task['id'])}/")
            if task["data"].get("external_id") != external_id:
                raise RuntimeError("任务详情与列表不一致")
        return task

    def import_task(self, task):
        return self.import_batch([task])

    def import_batch(self, tasks):
        ids = [t["data"]["external_id"] for t in tasks]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("任务批次为空或 external_id 重复")
        return self._request("POST", f"/api/projects/{self.project}/import", tasks)

    def export(self, dest, *, root=None, round_id=None, external_id=None):
        # 直接保留 API 全部人工标注与取消状态，交由三态门禁独立裁定。
        tasks = list(self.tasks())
        if round_id:
            from scripts.select_round import load_union
            expected = {row["image_sha256"] + "_" + row["model_version"]: row
                        for row in load_union(root, round_id)}
            tasks = [t for t in tasks if t["data"].get("external_id") in expected]
            if (len(tasks) != len(expected)
                    or {t["data"]["external_id"] for t in tasks} != set(expected)):
                raise ValueError("入选并集中的任务缺失或存在重复，请先完成外部对账")
            for task in tasks:
                ext = task["data"]["external_id"]
                info = expected[ext]
                original = build_task(task["data"]["image"], info["image_id"], ext,
                                      info["model_version"], info["rows"], info["width"], info["height"])
                if not matches(task, original):
                    raise ValueError(f"{info['image_id']} 外部预测与选样时的快照不同")
        elif external_id:
            tasks = [t for t in tasks if t["data"].get("external_id") == external_id]
            if len(tasks) != 1:
                raise ValueError("未找到唯一对应的外部任务")
        if not tasks or any("annotations" not in t for t in tasks):
            raise ValueError("项目为空或权限不足，未导出")
        dump_locked(dest, tasks)
        return len(tasks)


def reconcile(client, tasks):
    """拆分已核对和从未发现的记录，任何同 ID 内容差异均停止，避免覆盖历史。"""
    expected = {t["data"]["external_id"]: t for t in tasks}
    if len(expected) != len(tasks):
        raise ValueError("待导入任务 external_id 重复")
    matched = set()
    for task in client.tasks():
        ext = task["data"].get("external_id")
        if ext not in expected:
            continue
        if ext in matched or not matches(task, expected[ext]):
            raise ValueError(f"已存在的任务重复或内容不匹配 {expected[ext]['data']['image_id']}")
        matched.add(ext)
    return [v for k, v in expected.items() if k not in matched]


def send_once(client, root, tasks, *, timeout=12):
    """在请求前记录尝试。同一批次在响应丢失后只做对账，避免自动重投。"""
    pending = reconcile(client, tasks)
    if not pending:
        return len(tasks)
    attempt_dir = root / "registry/ls_attempts"
    scope = f"{client.url}/{client.project}/"
    paths = [attempt_dir / (sha((scope + t["data"]["external_id"]).encode()) + ".json")
             for t in pending]
    if not any(p.exists() for p in paths):
        for path, task in zip(paths, pending):
            dump_locked(path, dict(image_id=task["data"]["image_id"], project_id=client.project,
                                   external_id=task["data"]["external_id"]))
        try:
            client.import_batch(pending)
        except (RuntimeError, TimeoutError):
            # HTTP 丢失时外部可能已建单，只查询，不重复写入。
            pass
    deadline = time.monotonic() + timeout
    while True:
        missing = reconcile(client, tasks)
        if not missing:
            return len(tasks)
        if time.monotonic() >= deadline:
            raise RuntimeError(f"仍有 {len(missing)} 个任务待同步，请先查外部项目和导入记录，未重复投递")
        time.sleep(1)


def prepare(root, split, output, study=None, worker=None, mode=None):
    """固定导入文件，重试时不再调用 OCR。计时首稿与正式裁定项目分离。"""
    from ml_backend.server import Assets

    if output.exists():
        raise FileExistsError("正式导入文件已存在，请直接使用其原始快照")
    assets = Assets(root, split)
    timings = []
    if study is None:
        if worker or mode:
            raise ValueError("计时项目请同时提供 --study、--worker、--mode")
        tasks = [assets.task(i, timings=timings) for i in sorted(assets.records)]
    else:
        if split != "R0_train" or worker not in ("1", "2") or mode not in ("manual", "assisted"):
            raise ValueError("计时项目仅处理 R0_train，须指定单个标注员和模式")
        assignments = load_locked(study / "plan.json")["assignments"]
        selected = [s for s in assignments if s["worker"] == worker and s["mode"] == mode]
        if len(selected) != 10 or len({s["image_id"] for s in selected}) != 10:
            raise ValueError("交叉计时计划无效")
        tasks = [assets.task(s["image_id"], study=s, timings=timings) for s in selected]
    dump_locked(output, tasks)
    if timings:
        dump_locked(output.with_suffix(".timing.json"), timings)
    return len(tasks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("create").add_argument("--title", required=True)
    sub.add_parser("attach").add_argument("--url", required=True)
    build = sub.add_parser("prepare")
    build.add_argument("--split", choices=("R0_train", "val_fixed", "locked_test"), required=True)
    build.add_argument("--out", type=Path, required=True)
    build.add_argument("--study", type=Path)
    build.add_argument("--worker", choices=("1", "2"))
    build.add_argument("--mode", choices=("manual", "assisted"))
    for name in ("import", "status"):
        sub.add_parser(name).add_argument("--file", type=Path, required=True)
    export = sub.add_parser("export")
    export.add_argument("--out", type=Path, required=True)
    filters = export.add_mutually_exclusive_group()
    filters.add_argument("--round", choices=("R1", "R2", "R3"))
    filters.add_argument("--external-id")
    args = parser.parse_args()
    if args.action == "prepare":
        print("已生成", prepare(args.root, args.split, args.out, args.study, args.worker, args.mode), "项")
        return
    client = LSClient.from_env(create=args.action == "create")
    if client is None:
        parser.error("尚未配置 LS_URL、LS_TOKEN 与标注项目")
    if args.action == "create":
        print("项目编号", client.create_project(args.title)["id"])
    elif args.action == "attach":
        print("ML Backend 编号", client.attach_ml(args.url)["id"])
    elif args.action == "export":
        count = client.export(args.out, root=args.root, round_id=args.round, external_id=args.external_id)
        print("导出", count, "项，请独立复核")
    else:
        jobs = load_locked(args.file)
        if args.action == "status":
            print("待同步", len(reconcile(client, jobs)), "总数", len(jobs))
        else:
            print("已核对", send_once(client, args.root, jobs), "项")


if __name__ == "__main__":
    main()
