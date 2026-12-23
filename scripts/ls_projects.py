"""建立相互独立的八个 Label Studio 项目。默认只打印计划，不连接远端。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from xml.etree import ElementTree as ET

from scripts.ingest_and_split import dump_locked, load_locked, sha
from scripts.ls_api_client import LSClient

ROLES = ("R0", "val_fixed", "locked_test", "feedback",
         "A1_manual", "A2_assisted", "B1_assisted", "B2_manual")
TEMPLATE = Path(__file__).resolve().parents[1] / "configs/label_studio.xml"


def plan(prefix):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,28}",prefix):
        raise ValueError("请使用 1 至 28 位字母、数字、短横线或下划线作为项目名前缀")
    return {role: f"{prefix}-{role}" for role in ROLES}


def list_projects(client):
    page = 1
    seen = set()
    while True:
        result = client._request("GET", "/api/projects/", page=page, page_size=50)
        rows = result if isinstance(result, list) else result["results"]
        if not isinstance(rows, list):
            raise ValueError("项目列表格式异常")
        for project in rows:
            pid = int(project["id"])
            if pid <= 0 or pid in seen:
                raise ValueError("项目分页重复或缺少唯一编号")
            seen.add(pid)
            yield project
        if not rows or isinstance(result, list):
            return
        if "count" in result and len(seen)>=int(result["count"]):
            return
        if "next" in result and not result["next"]:
            return
        if "count" not in result and "next" not in result:
            raise ValueError("项目列表缺少分页信息")
        page += 1


def ensure_projects(client, prefix, manifest):
    """复跑时只复用已有且模板一致的专用项目。其他同名项目不进行修改。"""
    targets = plan(prefix)
    xml = TEMPLATE.read_text(encoding="utf-8")
    digest = sha(xml.encode())
    home = sha(client.url.rstrip("/").encode())
    empty = {"site_sha256":home, "prefix":prefix, "template_sha256":digest}
    prior = load_locked(manifest) if manifest.exists() else None
    if prior is not None and any(prior.get(k)!=v for k,v in empty.items()):
        raise ValueError("已有项目清单对应其他地址、模板或前缀")
    existing = {}
    for p in list_projects(client):
        if p["title"] in targets.values():
            if p["title"] in existing:
                raise ValueError("存在同名项目，请检查前缀后重试")
            existing[p["title"]] = int(p["id"])
    def marker(title):
        return f"NutriLoop managed project · {title} · {digest[:16]}"
    def verify(pid,title):
        row = client._request("GET", f"/api/projects/{pid}/")
        if (int(row["id"])!=pid or row["title"]!=title or row.get("description")!=marker(title)
                or ET.canonicalize(row["label_config"],strip_text=True)!=ET.canonicalize(xml,strip_text=True)):
            raise ValueError(f"{title} 已存在且来源或模板不一致，未覆盖")
    # 先确认全部已有项目，防止刚创建部分项目才发现名称冲突。
    for title,pid in existing.items():
        verify(pid,title)
    ids = {role:existing[name] for role,name in targets.items() if name in existing}
    if prior is not None and ids!=prior["projects"]:
        raise ValueError("外部项目编号与已存档清单不同，未重建")
    for role,title in targets.items():
        if role in ids:
            continue
        new = client._request("POST", "/api/projects/",
                              {"title":title,"label_config":xml,"description":marker(title)})
        pid = int(new["id"])
        verify(pid,title)
        ids[role] = pid
    if len(set(ids.values()))!=len(ROLES):
        raise ValueError("项目编号重复，请复核项目清单")
    if prior is None:
        dump_locked(manifest,{**empty,"projects":ids})
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix",default="NutriLoop")
    parser.add_argument("--out",type=Path,default=Path("registry/ls_projects.json"))
    parser.add_argument("--apply",action="store_true")
    args = parser.parse_args()
    records = plan(args.prefix)
    if args.apply:
        client = LSClient.from_env(create=True)
        if client is None:
            parser.error("请通过密钥管理器配置 LS_URL、LS_TOKEN 和 LS_AUTH")
        records = ensure_projects(client,args.prefix,args.out)
    print(json.dumps(records,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
