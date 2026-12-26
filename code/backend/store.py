"""本项目的队列与历史。和外部 Label Studio 只通过 HTTP 交换数据。"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from uuid import uuid4
import hashlib
import json
import sqlite3
import threading

import numpy as np
from PIL import Image

def now():
    return datetime.now(timezone.utc).isoformat()

def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))

@contextmanager
def database(root, write=False):
    filename = Path(root) / "registry/feedback_queue.db"
    db = sqlite3.connect(filename, timeout=10)
    db.row_factory = sqlite3.Row
    try:
        db.execute("PRAGMA foreign_keys=ON")
        with db:
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db
    finally:
        db.close()

def init_db(root):
    """初始化 SQLite 反馈队列与不可变预测快照库（启用 WAL 模式与 UPDATE 阻断触发器）。"""
    (Path(root) / "registry").mkdir(parents=True, exist_ok=True)
    with database(root) as db:
        db.executescript("""
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS predictions(
         prediction_id TEXT PRIMARY KEY, path TEXT NOT NULL, image_id TEXT NOT NULL, image_sha256 TEXT NOT NULL,
         phash TEXT NOT NULL, basis TEXT, serving_size REAL, serving_unit TEXT, solid INTEGER NOT NULL,
         model_version TEXT NOT NULL, deployment_version TEXT NOT NULL, thresholds TEXT NOT NULL,
         rows TEXT NOT NULL, created_at TEXT NOT NULL);
        CREATE TRIGGER IF NOT EXISTS immutable_result BEFORE UPDATE ON predictions
         BEGIN SELECT RAISE(ABORT,'原始快照不可改写'); END;
        CREATE TABLE IF NOT EXISTS feedback_events(
         feedback_event_id TEXT PRIMARY KEY, prediction_id TEXT REFERENCES predictions(prediction_id),
         row_label TEXT NOT NULL, user_verdict TEXT NOT NULL, reasons TEXT NOT NULL,
         correction TEXT, confirmed INTEGER NOT NULL, body TEXT NOT NULL, submitted_at TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS feedback_lookup ON feedback_events(prediction_id);
        CREATE TABLE IF NOT EXISTS ls_tasks(
         external_id TEXT PRIMARY KEY, image_sha256 TEXT NOT NULL, model_version TEXT NOT NULL,
         prediction_id TEXT REFERENCES predictions(prediction_id), phash TEXT, ls_task_id TEXT,
         sync_status TEXT DEFAULT 'pending_sync' CHECK(sync_status IN ('pending_sync','synced','sync_failed')),
         report_count INTEGER NOT NULL DEFAULT 0, near_duplicate_target_id TEXT,
         review_status TEXT DEFAULT 'pending', approved_annotation_id TEXT, annotation_sha256 TEXT,
         reviewer TEXT, last_attempt REAL, error TEXT, UNIQUE(image_sha256,model_version));
        CREATE TABLE IF NOT EXISTS analysis_timings(
         created_at TEXT, source TEXT, elapsed_ms REAL, cloud_ms REAL, reason TEXT);
        """)

def phash(image):
    """灰度缩略图的低频 DCT 感知哈希只供人工查重。"""
    pixels = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS), float)
    dct = np.cos(np.pi / 32 * (np.arange(32) + .5) * np.arange(8)[:,None])
    freq = (dct @ pixels @ dct.T).ravel()
    return np.packbits(freq > np.median(freq[1:])).tobytes().hex()

def snapshot(root, raw, rows, version, thresholds, basis, serving_size=None, serving_unit=None,
             solid=False, image_id=None):
    """持久化脱敏 PNG 原图与当时模型预测快照（含 SHA-256 与 pHash），返回唯一 prediction_id。"""
    digest = hashlib.sha256(raw).hexdigest()
    path = Path("runtime") / "images" / (digest + ".png")
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        temp = target.with_suffix("." + uuid4().hex + ".tmp")
        temp.write_bytes(raw)
        temp.replace(target)
    elif hashlib.sha256(target.read_bytes()).hexdigest() != digest:
        raise ValueError("脱敏图存储异常")
    pid = uuid4().hex
    with Image.open(BytesIO(raw)) as image:
        fingerprint = phash(image)
    with database(root, True) as db:
        db.execute("INSERT INTO predictions VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   (pid,str(path),image_id or digest,digest,fingerprint,basis,serving_size,serving_unit,
                    int(solid),version,version,encode(thresholds),encode(rows),now()))
    return pid

def prediction(db, pid):
    row = db.execute("SELECT * FROM predictions WHERE prediction_id=?", (pid,)).fetchone()
    if not row:
        raise KeyError("未找到本次识别")
    p = dict(row)
    for key in ("thresholds","rows"):
        p[key] = json.loads(p[key])
    p["solid"] = bool(p["solid"])
    return p

def events(db,pid):
    return [json.loads(r[0]) | {"submitted_at": r[1]} for r in db.execute(
        "SELECT body,submitted_at FROM feedback_events WHERE prediction_id=? ORDER BY rowid",(pid,))]

def enqueue(db,p,report=True):
    """将异常样本写入回流队列：按 (image_sha256, model_version) 精确去重累加报错次数，并用 pHash 标记近重复样本。"""
    ext = p["image_sha256"] + "_" + p["model_version"]
    other = None
    best = 6
    for row in db.execute("SELECT external_id,phash FROM ls_tasks WHERE phash IS NOT NULL AND image_sha256!=?",
                          (p["image_sha256"],)):
        d = (int(row["phash"],16) ^ int(p["phash"],16)).bit_count()
        if d < best:
            best, other = d, row["external_id"]
    db.execute("""INSERT INTO ls_tasks(external_id,image_sha256,model_version,prediction_id,phash,
                report_count,near_duplicate_target_id) VALUES(?,?,?,?,?,?,?)
                ON CONFLICT(image_sha256,model_version) DO UPDATE SET
                report_count=ls_tasks.report_count+excluded.report_count""",
               (ext,p["image_sha256"],p["model_version"],p["prediction_id"],p["phash"],int(report),other))
    return ext

def submit(root,event):
    """幂等写入用户反馈事件：相同 feedback_event_id 重复提交直接忽略，异常/疑点事件自动入队等待回流标注平台。"""
    with database(root,True) as db:
        p = prediction(db,event["prediction_id"])
        prior = db.execute("SELECT body FROM feedback_events WHERE feedback_event_id=?",
                           (event["feedback_event_id"],)).fetchone()
        if prior:
            if prior[0] != encode(event):
                raise ValueError("事件号已被另一条反馈使用")
            return True,None
        db.execute("INSERT INTO feedback_events VALUES(?,?,?,?,?,?,?,?,?)",(
            event["feedback_event_id"],event["prediction_id"],event["row_label"],
            event["user_verdict"],encode(event["reasons"]),event["correction"],
            int(event["confirmed"]),encode(event),now()))
        return False, enqueue(db,p) if event["user_verdict"] in ("wrong","label_issue") else None

def counts(root):
    with database(root) as db:
        row = db.execute("""SELECT COUNT(CASE WHEN sync_status='synced'
            AND review_status='pending' THEN 1 END), COUNT(CASE WHEN sync_status!='synced' THEN 1 END)
            FROM ls_tasks""").fetchone()
    return {"pending_review":row[0],"pending_sync":row[1]}

class Synchronizer:
    """单进程串行对账。导入响应不作为成功证据。先查外部 ID，再决定是否补建。"""
    def __init__(self,root,client,base):
        self.root,self.client,self.base = root,client,base.rstrip("/")
        self.lock = threading.Lock()

    def pending(self):
        with database(self.root) as db:
            return [r[0] for r in db.execute("""SELECT external_id FROM ls_tasks
              WHERE sync_status!='synced' ORDER BY report_count DESC,rowid""")]

    def sync(self,ext):
        """将单条待回流异常任务同步至外部 Label Studio：先按 external_id 查重再补建，并核对预测快照一致性。"""
        import time
        from scripts.ls_api_client import build_task,matches
        with self.lock:
            with database(self.root) as db:
                task = db.execute("SELECT * FROM ls_tasks WHERE external_id=?", (ext,)).fetchone()
                if not task or task["sync_status"]=="synced":
                    return
                p = prediction(db,task["prediction_id"])
            if self.client is None:
                return
            tid = error = None
            try:
                with Image.open(self.root / p["path"]) as img:
                    expected = build_task(self.base+"/api/images/"+p["prediction_id"],p["image_id"],
                                        ext,p["model_version"],p["rows"],img.width,img.height)
                found = self.client.lookup(ext)
                # 异步导入可能短时间不可见。未知结果时暂缓重发，避免重复任务。
                if found is None and (not task["last_attempt"] or time.time()-task["last_attempt"]>120):
                    with database(self.root, True) as db:
                        db.execute("UPDATE ls_tasks SET last_attempt=? WHERE external_id=?", (time.time(),ext))
                    self.client.import_task(expected)
                    found = self.client.lookup(ext)
                if not found or not matches(found,expected):
                    raise ValueError("外部任务或历史预测尚未核实")
                tid = str(found["id"])
            except Exception as exc:
                # 只记类型，避免写入完整带鉴权的请求内容。
                error = type(exc).__name__
            with database(self.root,True) as db:
                db.execute("UPDATE ls_tasks SET sync_status=?,ls_task_id=?,error=? WHERE external_id=?",
                           ("synced" if tid else "sync_failed",tid,error,ext))

    def retry(self):
        for ext in self.pending():
            self.sync(ext)
