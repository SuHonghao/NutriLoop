"""对账、候选并集补单和首次 R0 闭环证据。只读取已入选图及正式复核结果。"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
from PIL import Image
from backend import store
from scripts.ingest_and_split import dump_locked,load_locked,sha,load_partitions
from scripts.ls_api_client import LSClient
from scripts.export_snapshot import _db,_reviewed
from contextlib import closing

def stage_union(root,rd):
    from scripts.select_round import load_union
    entries=load_union(root,rd)
    registry=json.loads((root/"registry/model_registry.json").read_text())
    for r in entries:
        raw=(root/r["path"]).read_bytes()
        if sha(raw)!=r["image_sha256"]:
            raise ValueError(r["image_id"]+" 图片变动")
        version=r["model_version"]
        with store.database(root) as db:
            if db.execute("SELECT 1 FROM ls_tasks WHERE image_sha256=? AND model_version=?",
                          (r["image_sha256"],version)).fetchone():
                continue
        pid=store.snapshot(root,raw,r["rows"],version,registry[version]["thresholds"],
                           None,image_id=r["image_id"])
        with store.database(root,True) as db:
            store.enqueue(db,store.prediction(db,pid),report=False)
    return len(entries)

def loop(root,task):
    """使用已同步的 R0 报错与人工复核标注做独立试导出，不覆盖正式训练样本。"""
    from scripts.gatekeeper import is_approved
    if not is_approved(root,"R0"):
        raise ValueError("请先核实 R0 准入记录")
    item=next((r for r in load_partitions(root) if r["image_id"]==task["data"]["image_id"]
               and r["split"]=="R0_train"),None)
    if not item:
        raise ValueError("首次联调须使用 R0 训练侧的归正图")
    ext=item["image_sha256"]+"_R0"
    if task["data"]["external_id"]!=ext:
        raise ValueError("必须为 R0 线上反馈任务")
    with closing(_db(root)) as db:
        r=_reviewed(root,db,item,task)
        record=db.execute("""SELECT * FROM ls_tasks WHERE external_id=? AND report_count>=1
          AND prediction_id IS NOT NULL""",(ext,)).fetchone()
        if not record:
            raise ValueError("缺少 R0 报错与建单记录")
        pid=record["prediction_id"]
    folder=root/"reports/loop_check"/pid
    folder.mkdir(parents=True,exist_ok=True)
    labels,gt=[],[]
    with Image.open(root/r["path"]) as im:
        for k,row in enumerate(r["rows"]):
            labels.append(str(k)+" "+" ".join(str(x) for x in row["yolo"]))
            name=row["row_label"]+".png"
            im.crop(row["bbox"]).save(folder/name)
            gt.append(name+"\t"+row["text"])
    (folder/"det.txt").write_text("\n".join(labels)+"\n")
    (folder/"rec_gt.txt").write_text("\n".join(gt)+"\n")
    dump_locked(root/"registry/loop_check.json",dict(passed=True,prediction_id=pid,
        external_id=ext,task_id=r["task_id"],annotation_sha256=r["annotation_sha256"],
        image_id=r["image_id"],created_at=store.now(),
        files={p.name:sha(p.read_bytes()) for p in folder.iterdir() if p.is_file()}))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("operation",choices=["status","retry","union","loop"])
    parser.add_argument("--round",choices=["R1","R2","R3"])
    parser.add_argument("--root",type=Path,default=Path.cwd())
    parser.add_argument("--task",help="完成复核登记后的单条 LS 任务 JSON",type=Path)
    args=parser.parse_args()
    root=args.root.resolve()
    store.init_db(root)
    if args.operation=="loop":
        if not args.task:
            parser.error("需要 --task")
        obj=json.loads(args.task.read_text())
        if isinstance(obj,list) and len(obj)==1:
            obj=obj[0]
        if not isinstance(obj,dict):
            parser.error("请只提供本次联调的一条任务")
        loop(root,obj)
    if args.operation=="union":
        if not args.round:
            parser.error("需要 --round")
        print("已核对并集",stage_union(root,args.round))
    if args.operation in ("retry","union"):
        client=LSClient.from_env()
        if not client:
            parser.error("请先配置 LS_URL、LS_PROJECT_ID、LS_TOKEN")
        sync=store.Synchronizer(root,client,os.environ.get("NUTRILOOP_PUBLIC_URL","http://127.0.0.1:8080"))
        sync.retry()
    print(store.counts(root))

if __name__=="__main__":
    main()
