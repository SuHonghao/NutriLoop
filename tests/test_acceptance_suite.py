"""规格书 TC-01 至 TC-08。网络、推理和图片均使用隔离样例，绝不训练。"""
from copy import deepcopy
from io import BytesIO
from pathlib import Path
import json
import time

from PIL import Image
from fastapi.testclient import TestClient
import pytest

from backend import store
from backend.main import create_app
from backend.runtime import Loaded,Runtime
from core.metrics import evaluate
from core.nrv_validator import validate
from scripts import gatekeeper
from tests import test_data

FIX=Path(__file__).parent/"fixtures"
TH={"det":.5,"rec":.7}
S="sodium_row"
E="energy_row"
P="protein_row"

def rows(sodium="680 mg 34%"):
    items=json.loads((FIX/"example.json").read_text())
    items[2]["text"]="钠 "+sodium
    return items

class Predictor:
    def __init__(self,output):
        self.output=output
    def predict(self,image):
        return deepcopy(self.output)

def client(root,output=None,ls=None,cloud=None):
    runtime=Runtime(root)
    runtime.current=Loaded("R0",Predictor(rows() if output is None else output),TH)
    return TestClient(create_app(root,runtime=runtime,demo=True,client=ls,cloud=cloud))

def predict(c):
    r=c.post("/api/predict",files={"file":("image.png",(FIX/"example.png").read_bytes(),"image/png")},
             data={"basis":"100g","solid":"true"})
    assert r.status_code==200,r.text
    return r.json()

def report(pid,eid="e1",key=S,text=None):
    return dict(prediction_id=pid,feedback_event_id=eid,row_label=key,user_verdict="wrong",
                reasons=["数字错"],correction=text,confirmed=bool(text))

def test_tc01():
    good,bad=[validate(rows(t),"100g",TH)[S] for t in ("680 mg 34%","880 mg 34%")]
    assert (good["calculated"],good["status"])==(34,"GREEN")
    assert (bad["calculated"],bad["delta"],bad["status"])==(44,10,"YELLOW")

def test_tc02(tmp_path):
    pred=rows("880 mg 44%")
    c=client(tmp_path,pred)
    p=predict(c)
    assert p["checks"][S]["status"]=="GREEN"
    result=c.post("/api/feedback",json=report(p["prediction_id"])).json()["prediction"]
    assert result["blocked"]==[S]
    data=[dict(image_id="test",product_id="A",condition="clear",rows=rows(),predictions=pred)]
    assert evaluate(data,TH)["ablation"]["missed"]==1
    assert '有误' in (FIX.parents[1]/"frontend/web/app.js").read_text()

def test_tc03():
    two,three,zero=[validate(rows(s),"100g",TH)[S] for s in ("680 mg 32%","680 mg 31%","0 mg 2%")]
    assert two["status"]=="GREEN" and two["delta"]==2
    assert three["status"]=="YELLOW" and three["delta"]==3
    assert zero["status"]=="YELLOW" and zero["codes"]==["zero"]

def test_tc04(tmp_path):
    a,b,_=rows()
    p=predict(client(tmp_path,[a,b,b]))
    assert p["missing"]==[S] and set(p["blocked"])=={P,S}
    assert p["checks"][P]["status"]==p["checks"][S]["status"]=="RED"
    assert "duplicate" in p["checks"][P]["codes"] and "missing" in p["checks"][S]["codes"]

def test_tc05(tmp_path):
    calls=[]
    def slow(payload):
        calls.append(payload)
        time.sleep(3.4)
        return {"text":"晚到的结果"}
    bad=rows("880 mg 34%")
    bad[0]["text"]="能量 840千焦 20%"
    c=client(tmp_path,bad,cloud=slow)
    pid=predict(c)["prediction_id"]
    request=dict(prediction_id=pid,portion=50,focus="钠")
    assert c.post("/api/feedback",json=report(pid,"fix1",E,"能量 1680 千焦 20%")).is_success
    r=c.post("/api/analyze",json=request)
    assert not calls and r.status_code==409 and r.json()["blocked"]==[S] and "source" not in r.json()
    assert c.post("/api/feedback",json=report(pid,"fix2",S,"钠 680毫克 34%")).is_success
    card=c.post("/api/analyze",json=request).json()
    assert len(calls)==1 and card["source"]=="local" and card["timed_out"]
    assert float(card["values"][S]["value"])==340
    assert c.get("/api/replay/fix2").json()["original"]==bad

class LostReply:
    def __init__(self):
        self.created=[]
    def lookup(self,external_id):
        return next((t for t in self.created if t["data"]["external_id"]==external_id),None)
    def import_task(self,task):
        self.created.append(deepcopy(task)|{"id":123})
        raise TimeoutError("响应丢失")

def test_tc06(tmp_path):
    ls=LostReply()
    c=client(tmp_path,ls=ls)
    pid=predict(c)["prediction_id"]
    body=report(pid)
    assert c.post("/api/feedback",json=body).json()["duplicate"] is False
    first=deepcopy(ls.created)
    assert len(first)==1 and store.counts(tmp_path)=={"pending_sync":1,"pending_review":0}
    assert c.post("/api/feedback",json=body).json()["duplicate"] is True
    c.app.state.sync.retry()
    assert store.counts(tmp_path)=={"pending_sync":0,"pending_review":1}
    pid2=predict(c)["prediction_id"]
    assert c.post("/api/feedback",json=report(pid2,"e2",S,"钠 600毫克 30%")).is_success
    assert ls.created==first and store.counts(tmp_path)["pending_review"]==1
    with store.database(tmp_path) as db:
        task=db.execute("SELECT * FROM ls_tasks").fetchone()
        assert task["report_count"]==2 and task["prediction_id"]==pid
        assert db.execute("SELECT count(*) FROM feedback_events").fetchone()[0]==2

def test_tc07(tmp_path):
    test_data.test_tc07(tmp_path)

def test_tc08(tmp_path,monkeypatch):
    old=dict(correct=14,missed=1,p95_ms=81,size_mb=11,healthy=True,total=18,split="val_fixed")
    assert not gatekeeper.decide("R1_feedback",dict(old,correct=13),old,100)["passed"]
    assert not gatekeeper.decide("R1_random",dict(old,correct=15),old,100)["passed"]
    c=client(tmp_path)
    reg=tmp_path/"registry"
    (reg/"approvals").mkdir()
    (reg/"approvals/R1_feedback.json").write_text('{"previous":"R0"}')
    (reg/"model_registry.json").write_text('{"R1_feedback":{"thresholds":{"det":0.5,"rec":0.7}}}')
    monkeypatch.setattr(gatekeeper,"is_approved",lambda root,version:True)
    def damaged(*_):
        raise OSError("权重损坏")
    monkeypatch.setattr("core.inference.load_model",damaged)
    monkeypatch.setenv("NUTRILOOP_ADMIN_KEY","test-only")
    r=c.post("/api/models/switch",json={"version":"R1_feedback"},headers={"X-Admin-Key":"test-only"})
    assert r.status_code==409 and predict(c)["model_version"]=="R0"
    assert "R1_feedback" in json.loads((reg/"model_registry.json").read_text())
