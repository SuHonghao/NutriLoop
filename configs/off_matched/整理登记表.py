"""离线合并人工复核、同基准候补与实拍登记。只写新文件，不接触模型。"""
import argparse
import csv
import hashlib
from pathlib import Path
from collections import Counter
import re

base=Path(__file__).resolve().parent

def load(name):
    with (base/name).open(encoding='utf-8-sig',newline='') as f:
        result=list(csv.DictReader(f,strict=True))
    if not result or any(None in r or None in r.values() for r in result):
        raise SystemExit(f'请核对 CSV 列和内容 {name}')
    return result

def need(condition,message):
    if not condition:
        raise SystemExit('请先处理 '+message)

def keyed(rows):
    data={r['image_id']:r for r in rows}
    need(len(rows)==len(data),'重复图片编号')
    return data

def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',default='photos.csv',help='现有的登记表，默认为原始草稿')
    p.add_argument('--review',help='复核页面导出的合并意见')
    p.add_argument('--swap',nargs=2,action='append',default=[],metavar=('OUT_ID','IN_ID'),help='原图编号及候补编号，可重复')
    p.add_argument('--self',nargs='+',default=[],help='一份或两份实拍登记表')
    p.add_argument('--out',help='另存为本目录下一个新 CSV，省略则仅读取')
    p.add_argument('--accept-reviewed',action='store_true',help='确认已完成脱敏与元数据核验，将明确人工通过的公开图标为已核实')
    args=p.parse_args()
    need(not args.accept_reviewed or args.review,'必须提供人工意见表')
    form=load(args.input)
    data=keyed(form)
    backups=keyed(load('候补登记表.csv'))
    if 'r0_prelabel' in form[0]:
        for row in backups.values():
            row.setdefault('r0_prelabel','')
    audit=keyed(load('新增413张来源与筛查.csv'))
    registry={i:r for i,r in audit.items() if r['package']=='主包'}
    for r in load('验证集来源.csv'):
        registry[Path(r['draft_file']).stem]={**r,'file':r['draft_file']}
    for i,r in registry.items():
        f=base/r['file']
        need(f.is_file() and digest(f)==r['sha256'],i+' 缺图或原图摘要变化')
    need(len(data)==198 and len(registry)==186,'登记表或来源清单行数')
    notes=keyed(load(args.review)) if args.review else {}
    if args.review:
        need(set(notes)==set(registry) and all(r.get('decision') in ('pending','pass','reject') for r in notes.values()),'复核文件与本批照片不匹配')
    for old,new in args.swap:
        need(old in data and data[old]['source']=='public' and new not in data and new in backups,old+' 或 '+new+' 编号不可用')
        r=data[old]
        need(r['basis']==backups[new]['basis'],'候补计量基准不同')
        if args.review:
            need(notes[new]['decision']=='pass' and notes[old]['decision']=='reject','请先在复核页排除 '+old+' 并核实 '+new)
        row={**backups[new],'round':r['round'],'selection_group':r['selection_group']}
        row['note']+='，替换 '+old
        form[form.index(r)]=row
        del data[old]
        data[new]=row
        print('替换',old,new,row['round'],row['selection_group'])
    for path in args.self:
        for i,row in keyed(load(path)).items():
            if 'r0_prelabel' in form[0]:
                row.setdefault('r0_prelabel','')
            need(i in data and data[i]['round']=='locked_test' and set(row)==set(form[0]),'实拍表列名或编号错误 '+i)
            for k in ('product_id','round','condition','source','selection_group','pre_read'):
                need(data[i][k]==row[k],i+' 实拍分区或条件不一致')
            need(data[i]['verified']!='yes' or row==data[i],i+' 已确认记录有冲突')
            data[i].update(row)
    n=Counter(); groups={};codes={}; missing=[]; decisions=Counter()
    for row in form:
        i=row['image_id'];code=row['barcode'];rd=row['round'];key=row['selection_group']
        n[rd]+=1
        if rd in ('R1','R2','R3'):
            need(re.fullmatch(rd+r'_G(0[1-9]|1[0-9]|20)',key),i+' 配对编号')
            groups.setdefault(key,[]).append(row['basis'])
        else:need(not key,i+' 多余配对编号')
        if code:
            need(code.isascii() and code.isdigit() and codes.setdefault(code.zfill(13),row['product_id'])==row['product_id'],i+' 跨商品撞码或非数字条码')
        marker=row.get('r0_prelabel','')
        if marker:
            need(rd=='R0' and i in registry and marker=='rapidocr_1.4.4_ai_review_r0_v1:'+registry[i]['sha256'],
                 i+' 独立预标注须为 R0 且原图摘要一致')
        if rd=='locked_test':
            need(row['source']=='self' and row['pre_read']=='no',i+' 测试图来源或试读标记')
            f=(base/row['file']).resolve()
            need(base in f.parents,i+' 照片路径越界')
            if not f.is_file(): missing.append(i)
            continue
        need(i in registry and row['source']=='public' and row['pre_read']==('yes' if i.startswith('P') or marker else 'no'),i+' 来源或试读标记')
        need(all(row[k]==registry[i][k] for k in ('barcode','file','source_url','license')),i+' 原始来源不匹配')
        if i.startswith('P'):need(rd=='val_fixed',i+' 不得离开验证集')
        if args.review:
            decision=notes[i]['decision']
            decisions[decision]+=1
            if decision!='pass':row['verified']='no'
            elif args.accept_reviewed:row['verified']='yes'
    need(n==Counter(R0=24,val_fixed=6,R1=40,R2=40,R3=40,locked_test=48),'分区数量')
    need(len(groups)==60 and all(len(v)==2 and len(set(v))==1 for v in groups.values()),'分组数量或同组计量基准')
    print('公开原图摘要已核对 186 张。登记表共 198 个位置，三轮各 20 对。')
    if decisions:print('公开图意见',dict(decisions))
    print('实拍文件待补',len(missing),'张。尚未正式核实',sum(r['verified']!='yes' for r in form),'张。')
    if args.out:
        need(Path(args.out).name==args.out and args.out.lower().endswith('.csv'),'请使用本目录内一个新的 CSV 文件名')
        with (base/args.out).open('x',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(form[0]));w.writeheader();w.writerows(form)
        print('已另存',args.out)
    print('此检查不发布分区。正式入库仍须通过项目预检。')

if __name__=='__main__':main()
