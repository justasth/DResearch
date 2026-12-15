"""上海十一镇相关性复审。CPython 3.12，读取回收工作簿时需要 openpyxl 3.1.5。"""
from pathlib import Path
import argparse,csv,hashlib,json,random,collections,sys,os
from collections import Counter
here=Path(__file__).resolve().parent
seed=20261215
hash0='9b057807e7b6a210df4e06b7ecf3c5a043b008546585ab124ebfd85e9e511db9'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,rows):
    if not rows:raise ValueError('不能写空记录')
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def load(p):
    if digest(p)!=hash0:raise ValueError("rawdata.csv 与 5d73d54 发布版本不一致。请使用原始下载文件，不要另存。")
    with p.open(encoding='utf-8-sig',newline='') as f:rr=list(csv.DictReader(f))
    if len(set((r['古镇'],r['笔记ID']) for r in rr))!=len(rr) or len(set(r['检索记录ID'] for r in rr))!=len(rr):raise ValueError('重复记录')
    return rr
def pre(r):
    if r['标题筛选处理']=='排除':return '剔除'
    return {'相关':'保留','不相关':'剔除','待复核':'转人工'}[r['后续判定']]
def phase(r):return '标题初筛' if r['标题筛选处理']=='排除' else '后续判定'
def key(r):return r['检索记录ID']
def draw(rr):
    bins={k:sorted([r for r in rr if pre(r)==k],key=key) for k in ('保留','剔除','转人工')}
    n=sum(len(bins[k]) for k in ('保留','剔除'))
    quota=(len(bins['保留'])*660*2+n)//(2*n)
    rng=random.Random(seed)
    selected=rng.sample(bins['保留'],quota)+rng.sample(bins['剔除'],660-quota)
    if len({key(x) for x in selected})!=660:raise ValueError('样本数异常')
    rng.shuffle(selected)
    rows=[]
    for group,subset,prefix in [('一致性抽检',selected,'S'),('原转人工',bins['转人工'],'H')]:
        for i,r in enumerate(subset,1):
            x=dict(复核号=f'{prefix}{i:04d}',用途=group,古镇=r['古镇'],研究笔记ID=r['笔记ID'],检索记录ID=key(r),历史阶段=phase(r),历史判定=pre(r),历史人工标注=r['人工标注'] or '无单独标注',历史最终取舍='保留' if r['最终结果']=='保留' else '剔除',纳入一致率='是' if group=='一致性抽检' else '否')
            rows.append(x)
    return rows
def materials(rr,rows,out):
    out.mkdir(exist_ok=True,parents=True)
    save(out/'抽检660.csv',rows[:660]);save(out/'转人工302.csv',rows[660:])
    report=[]
    for t in ['全部']+list(dict.fromkeys(r['古镇'] for r in rr)):
        sub=[r for r in rr if t=='全部' or r['古镇']==t]
        sample=[r for r in rows[:660] if t=='全部' or r['古镇']==t]
        a=Counter(pre(r) for r in sub);b=Counter(r['历史判定'] for r in sample)
        report.append(dict(范围=t,全部记录=len(sub),保留层母数=a['保留'],剔除层母数=a['剔除'],二分类母数=a['保留']+a['剔除'],原转人工数=a['转人工'],保留层抽取=b['保留'],剔除层抽取=b['剔除'],其中标题剔除=sum(r['历史阶段']=='标题初筛' for r in sample),抽检合计=len(sample),抽检独立笔记=len(set(r['研究笔记ID'] for r in sample))))
    save(out/'样本分布.csv',report)
    print(report[0])
def answer(path,eligible,role):
    import openpyxl
    w=openpyxl.load_workbook(path,read_only=True,data_only=False)
    if w['填写说明']['B2'].value!=role:raise ValueError('研究员角色与文件不一致 '+role)
    it=w['独立判断'].values
    h=next(it);out={}
    if list(h[:7])!=['盲审编号','古镇','判断','原文依据或理由','标题','正文','话题标签']:raise ValueError('表头不同')
    for rec in it:
        if not any(rec):continue
        if len(rec)<7:rec=tuple(rec)+('',)*(7-len(rec))
        a,t,v,z,*other=rec
        if a in out or a not in eligible or eligible[a]['古镇']!=t:raise ValueError(f'{role} {a} 重复或编号、镇不匹配')
        if v not in ['保留','剔除'] or not isinstance(z,str) or not z.strip() or z.lstrip().startswith('='):raise ValueError(f'{role} {a} 缺有效投票或理由')
        if any(str(u or '')!=str(vv or '') for u,vv in zip(other[:3],(eligible[a][k] for k in ('标题','正文','话题标签')))):raise ValueError(f'{role} {a} 文本或顺序错配')
        out[a]=(v,z.strip())
    w.close()
    if set(out)!=set(eligible):raise ValueError(f'{role} 记录不全')
    return out
def resolve(a,b,c=None):
    if a not in ('保留','剔除') or b not in ('保留','剔除'):raise ValueError('缺独立判断')
    if a==b:
        if c is not None:raise ValueError('两人一致时不需仲裁')
        return a
    if c not in ('保留','剔除'):raise ValueError('有分歧但无第三人意见')
    return Counter([a,b,c]).most_common(1)[0][0]
def tally(rows):
    base=[r for r in rows if r['纳入一致率']=='是']
    if len(base)!=660:raise ValueError('完整复核660条后才能计算')
    result=[]
    for label in ('全部','保留','剔除'):
        sub=[r for r in base if label=='全部' or r['历史判定']==label]
        if not sub:raise ValueError('抽样层为空')
        n=len(sub);agree=sum(r['历史判定']==r['本轮多数意见'] for r in sub)
        result.append(dict(判定层=label,分母=n,一致条数=agree,不一致条数=n-agree,实测一致率=f'{agree/n:.4%}',人工保留=sum(r['本轮多数意见']=='保留' for r in sub),人工剔除=sum(r['本轮多数意见']=='剔除' for r in sub),甲乙一致数=sum(r['甲']==r['乙'] for r in sub),第三人仲裁数=sum(r['甲']!=r['乙'] for r in sub)))
    return result
def verify(rows,votes):
    if len(votes)!=len(rows):raise ValueError('复核表不完整')
    lookup={r['复核号']:r for r in votes}
    for r in rows:
        v=lookup[r['复核号']]
        if any(v[k]!=x for k,x in r.items()):raise ValueError('复核与原抽样键或判定冲突')
        if v['本轮多数意见']!=resolve(v['甲'],v['乙'],None if v['第三人']=='不适用' else v['第三人']):raise ValueError('多数意见错误')
        if v['决策路径']!=('双人一致' if v['甲']==v['乙'] else '第三人仲裁'):raise ValueError('决策路径错误')
        if v['判定一致']!=(('是' if v['历史判定']==v['本轮多数意见'] else '否') if v['纳入一致率']=='是' else '不适用'):raise ValueError('一致性标注错误')
    return tally(votes)
def collect(rows,out,a,b,c=None):
    link=json.loads((here/'内部复核'/'编号与文本.json').read_text(encoding='utf-8'))
    if len(link)!=len(rows) or set(link)!={r['复核号'] for r in rows}:raise ValueError('编号对应不完整')
    if any(link[r['复核号']]['古镇']!=r['古镇'] or link[r['复核号']]['检索记录ID']!=key(r) for r in rows):raise ValueError('样本对应关系不一致')
    rev={v['盲审编号']:v for v in link.values()}
    if len(rev)!=len(rows):raise ValueError('盲审编号重复')
    va=answer(a,rev,'甲');vb=answer(b,rev,'乙')
    conflict={k:rev[k] for k in rev if va[k][0]!=vb[k][0]}
    out.mkdir(parents=True,exist_ok=True)
    if conflict and not c:
        # 在本次真实分歧出现后才制作第三人盲审件。不携带前两人的投票或理由。
        import openpyxl,zipfile,io,xml.etree.ElementTree as ET
        from xml.sax.saxutils import escape
        tgt=out/'第三人独立判断.xlsx'
        if tgt.exists():raise FileExistsError('请先保存之前生成的仲裁表或换输出目录，避免覆盖')
        order=list(conflict);random.Random(seed+3).shuffle(order)
        ns='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
        with zipfile.ZipFile(here/'内部复核'/'仲裁版式.zip') as z,zipfile.ZipFile(tgt,'w',zipfile.ZIP_DEFLATED) as dst:
            for f in z.namelist():
                content=z.read(f)
                if f.endswith('worksheets/sheet1.xml'):
                    root=ET.fromstring(content);sd=root.find(ns+'sheetData')
                    template=sd.findall(ns+'row')[1]
                    from copy import deepcopy
                    for row in sd.findall(ns+'row')[1:]:sd.remove(row)
                    for i,k in enumerate(order,2):
                        x=conflict[k];new=deepcopy(template);new.set('r',str(i))
                        vals=[k,x['古镇'],'','',x['标题'],x['正文'],x['话题标签']]
                        for cell in new.findall(ns+'c'):
                            col=cell.get('r')[0];cell.set('r',col+str(i))
                            for ch in list(cell):cell.remove(ch)
                            cell.set('t','inlineStr')
                            ET.SubElement(ET.SubElement(cell,ns+'is'),ns+'t').text=vals[ord(col)-65]
                        sd.append(new)
                    for e in root.iter():
                        if e.tag in (ns+'dimension',ns+'autoFilter'):e.set('ref','A1:G'+str(len(order)+1))
                        if e.tag==ns+'dataValidation':e.set('sqref','C2:C'+str(len(order)+1))
                    content=ET.tostring(root,encoding='utf-8',xml_declaration=True)
                dst.writestr(f,content)
        print(f'共 {len(order)} 条真实分歧，已生成第三人独立判断.xlsx，尚不计算一致率。');return
    if c and not conflict:raise ValueError('无分歧不应提供仲裁表')
    vc=answer(c,conflict,'第三人') if conflict else {}
    votes=[];private=[]
    for r in rows:
        k=link[r['复核号']]['盲审编号']
        a1,b1=va[k][0],vb[k][0];v3=vc[k][0] if k in vc else None
        final=resolve(a1,b1,v3)
        v=dict(r,甲=a1,乙=b1,第三人=v3 or '不适用',决策路径='双人一致' if a1==b1 else '第三人仲裁',本轮多数意见=final,判定一致=('是' if r['历史判定']==final else '否') if r['纳入一致率']=='是' else '不适用')
        votes.append(v);private.append(dict(v,甲依据=va[k][1],乙依据=vb[k][1],第三人依据=vc[k][1] if v3 else '不适用'))
    s=verify(rows,votes)
    save(out/'本轮复审表决.csv',votes);save(out/'本轮实测一致率.csv',s)
    save(out/'内部留存_含判断依据.csv',private)
    print(s)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--raw',type=Path,default=here/'rawdata.csv')
    ap.add_argument('--out',type=Path,default=here/'复算')
    for f in ('a','b','c','votes'):ap.add_argument('--'+f,type=Path)
    q=ap.parse_args();rr=load(q.raw);rows=draw(rr)
    if q.votes:
        with q.votes.open(encoding='utf-8-sig',newline='') as f:print(verify(rows,list(csv.DictReader(f))))
    elif q.a or q.b or q.c:
        if not (q.a and q.b):raise ValueError('请同时提供甲乙独立回收件')
        collect(rows,q.out,q.a,q.b,q.c)
    else:materials(rr,rows,q.out)
if __name__=='__main__':main()
