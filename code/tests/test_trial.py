"""在线试用模式与正式模式分离。通用 OCR 测试只跑前向推理。"""
import json
from pathlib import Path
from io import BytesIO
import importlib.util
from fastapi.testclient import TestClient
from PIL import Image
import pytest
from backend import store
from backend.main import create_app
from tests.test_acceptance_suite import report, FIX, S

def test_trial_manual_no_cloud(tmp_path,monkeypatch):
    c=TestClient(create_app(tmp_path,demo=True))
    monkeypatch.setattr("core.nutrition_explainer._provider",lambda:pytest.fail("演示不访问外部接口"))
    assert c.get("/collection").is_success
    r=c.post("/api/predict",files={"file":("x.png",(FIX/"example.png").read_bytes())},
        data={"basis":"serving","serving_size":20,"serving_unit":"mL","masks":"[[0,0,16,16]]"})
    p=r.json()
    assert len(p["missing"])==3 and not p["rows"]
    assert Image.open(BytesIO(c.get(p["image_url"]).content)).getpixel((0,0))==(0,0,0)
    pid=p["prediction_id"]
    for row,text in zip(("energy_row","protein_row",S),("能量 1680千焦 20%","蛋白质 7.2克 12%","钠 680毫克 34%")):
        entry=report(pid,row,row,text)
        assert c.post("/api/feedback",json=entry).is_success
        assert c.post("/api/feedback",json={**entry,"correction":text+"!"}).status_code==422
    response=c.post("/api/analyze",json={"prediction_id":pid,"portion":10,"focus":"钠"}).json()
    assert response["source"]=="local" and response["portion_unit"]=="mL"
    assert response["values"][S]["value"]=="340"
    assert store.counts(tmp_path)=={"pending_sync":1,"pending_review":0}
    assert not (tmp_path/"data_assets").exists()
    assert c.post("/api/feedback",json=report(pid,"issue",S,None)|{"user_verdict":"label_issue"}).is_success
    assert c.post("/api/analyze",json={"prediction_id":pid,"portion":10}).status_code==409

def test_formal_offline(tmp_path,monkeypatch):
    for key in ("LS_URL","LS_PROJECT_ID","LS_TOKEN","NUTRILOOP_ADMIN_KEY"):
        monkeypatch.delenv(key,raising=False)
    c=TestClient(create_app(tmp_path))
    assert c.post("/api/example").status_code==404
    assert c.post("/api/models/switch",json={"version":"R0"}).status_code==403
    assert c.post("/api/predict",files={"file":("x.png",(FIX/"example.png").read_bytes())},
                  data={"basis":"100g"}).status_code==503
    with pytest.raises(ValueError):
        create_app(tmp_path,trial_ocr=True)

@pytest.mark.skipif(importlib.util.find_spec("rapidocr_onnxruntime") is None,reason="未装试读专用依赖")
def test_generic_inference(tmp_path):
    c=TestClient(create_app(tmp_path,demo=True,trial_ocr=True))
    example=c.post("/api/example").json()
    assert example["checks"][S]["value"]=="880" and example["blocked"]==[S]
    p=c.post("/api/example/read").json()
    assert p["model_version"]=="通用 OCR" and p["checks"][S]["value"]=="680"
    assert len(p["blocked"])==3
    for k in p["checks"]:
        assert p["checks"][k]["codes"]==["low_det"]
        assert c.post("/api/feedback",json={"feedback_event_id":k,"prediction_id":p["prediction_id"],
                "row_label":k,"user_verdict":"correct","confirmed":True}).is_success
    assert c.post("/api/analyze",json={"prediction_id":p["prediction_id"],"portion":50}).is_success
    assert not (tmp_path/"registry/model_registry.json").exists()

def test_r0_loop_and_isolation(tmp_path,monkeypatch):
    """用日常通道核对首轮回流。候选、固定验证与测试图均不可从此入口进入队列。"""
    from scripts.ingest_and_split import ingest,load_locked
    from scripts.export_snapshot import approve
    from scripts.queue_ops import loop
    from tests.test_data import _inputs,_results
    from tests.test_acceptance_suite import client,LostReply
    from tests.test_ls import _rows
    records=ingest(tmp_path,_inputs(tmp_path))
    ls=LostReply()
    c=client(tmp_path,_rows(),ls)
    def upload(rd):
        p=next(r for r in records if r["round"]==rd)
        return c.post("/api/predict",files={"file":("img.png",(tmp_path/p["path"]).read_bytes())},
                      data={"basis":"100g"})
    for rd in ("val_fixed","locked_test","R1","R2","R3"):
        assert upload(rd).status_code==422
    result=upload("R0").json()
    assert result["image_id"]=="P01_1"
    assert c.post("/api/feedback",json=report(result["prediction_id"])).is_success
    c.app.state.sync.retry()
    task=ls.created[0]
    task["annotations"]=[dict(id=320,was_cancelled=False,result=_results(),completed_by=1)]
    approve(tmp_path,[task],[dict(image_id="P01_1",task_id=123,annotation_id=320,reviewer="test")])
    monkeypatch.setattr("scripts.gatekeeper.is_approved",lambda root,v:v=="R0")
    loop(tmp_path,task)
    evidence=load_locked(tmp_path/"registry/loop_check.json")
    assert evidence["passed"] and len(evidence["files"])==5
    assert not (tmp_path/"data_assets/snapshots").exists()

def test_reencoding_preserves_only_known_unmodified_r0(tmp_path,monkeypatch):
    """不同压缩参数不应改写 R0 身份，不能绕开遮罩或分区锁。"""
    from scripts.ingest_and_split import ingest,sha
    from tests.test_data import _inputs
    from tests.test_acceptance_suite import client,LostReply
    from tests.test_ls import _rows
    from core.desensitizer import sanitize
    records=ingest(tmp_path,_inputs(tmp_path))
    c=client(tmp_path,_rows(),LostReply())
    def repack(raw,masks):
        buf=BytesIO()
        with Image.open(BytesIO(sanitize(raw,masks))) as im:
            im.save(buf,format="PNG",compress_level=0)
        return buf.getvalue()
    monkeypatch.setattr("backend.main.sanitize",repack)
    def upload(rd,masks="[]"):
        item=next(r for r in records if r["round"]==rd)
        raw=(tmp_path/item["path"]).read_bytes()
        assert raw!=repack(raw,[])
        return raw,c.post("/api/predict",files={"file":("x.png",raw)},data={"basis":"100g","masks":masks})
    for rd in ("val_fixed","locked_test","R1","R2","R3"):
        assert upload(rd)[1].status_code==422
        assert upload(rd,"[[0,0,2,2]]")[1].status_code==422
    raw,res=upload("R0")
    assert res.is_success and res.json()["image_id"]=="P01_1"
    assert c.get(res.json()["image_url"]).content==raw
    _,masked=upload("R0","[[0,0,2,2]]")
    assert masked.json()["image_sha256"]!=sha(raw)
    assert Image.open(BytesIO(c.get(masked.json()["image_url"]).content)).getpixel((0,0))==(0,0,0)
    def corrupted(raw,masks):
        return repack(raw,[[0,0,10,10]])
    monkeypatch.setattr("backend.main.sanitize",corrupted)
    assert upload("R0")[1].status_code==422
