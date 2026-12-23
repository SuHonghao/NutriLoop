"""只模拟公开接口，不运行标注服务、不创建持久账号。"""
import json
from types import SimpleNamespace

import pytest

from scripts.ingest_and_split import load_locked
from scripts.ls_projects import ensure_projects, plan
from scripts.ls_live_check import settings


def fake(records):
    def request(method,path,body=None,**kwargs):
        if path=="/api/projects/" and method=="GET":
            start = (kwargs["page"]-1)*3
            return {"results":records[start:start+3],"count":len(records)}
        if path=="/api/projects/" and method=="POST":
            records.append({**body,"id":len(records)+1})
            return records[-1]
        if path.startswith("/api/projects/") and method=="GET":
            return records[int(path.split("/")[-2])-1]
        raise AssertionError(method)
    return SimpleNamespace(url="http://127.0.0.1:8050",_request=request)


def test_setup_is_idempotent_and_survives_interruption(tmp_path):
    records = []
    remote = fake(records)
    manifest = tmp_path/"project_ids.json"
    ids = ensure_projects(remote,"Test",manifest)
    assert len(ids)==len(records)==8
    assert len(set(ids.values()))==8
    assert ensure_projects(remote,"Test",manifest)==ids and len(records)==8
    assert load_locked(manifest)["projects"]==ids
    another = tmp_path/"resumed.json"
    del records[-3:]
    assert ensure_projects(remote,"Test",another)==ids and len(records)==8
    assert load_locked(another)==load_locked(manifest)
    records[-1]["label_config"]="<View/>"
    with pytest.raises(ValueError,match="模板"):
        ensure_projects(remote,"Test",manifest)
    assert records[-1]["label_config"]=="<View/>"


def test_no_overwrite_of_unrelated_or_duplicate_project(tmp_path):
    records = [{"id":1,"title":"Test-R0","description":"separate experiment"}]
    dest = tmp_path/"registry.json"
    with pytest.raises(ValueError,match="未覆盖"):
        ensure_projects(fake(records),"Test",dest)
    assert len(records)==1 and not dest.exists()
    records.append({"id":2,"title":"Test-R0"})
    with pytest.raises(ValueError,match="同名"):
        ensure_projects(fake(records),"Test",dest)
    with pytest.raises(ValueError):
        plan("../outside")


def test_isolation(monkeypatch,tmp_path):
    monkeypatch.setenv("LABEL_STUDIO_USERNAME","must-not-use")
    monkeypatch.setenv("LS_TOKEN","must-not-use")
    monkeypatch.setenv("DATABASE_URL","must-not-use")
    monkeypatch.setenv("NUTRILOOP_ALLOW_TRAIN","cloudstudio")
    env=settings(tmp_path,"fixture")
    assert "must-not-use" not in json.dumps(env)
    assert "NUTRILOOP_ALLOW_TRAIN" not in env
    assert env["LABEL_STUDIO_BASE_DATA_DIR"]==str(tmp_path/"state")
    assert env["LABEL_STUDIO_COLLECT_ANALYTICS"]=="false"
    assert env["LABEL_STUDIO_LATEST_VERSION_CHECK"]=="false"
