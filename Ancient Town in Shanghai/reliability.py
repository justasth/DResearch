"""上海十一镇相关性复审。CPython 3.12，只依赖标准库。默认生成抽检与历史转人工清单，缺少独立意见时不推算一致率。"""
from pathlib import Path
import argparse,csv,hashlib,random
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
    if digest(p)!=hash0:raise ValueError("rawdata.csv 与发布版校验值不一致。请使用原始下载文件，不要另存。")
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
    if len(lookup)!=len(votes) or set(lookup)!={r["复核号"] for r in rows}:raise ValueError("回收表编号缺失、重复或错配")
    for r in rows:
        v=lookup[r['复核号']]
        if any(v[k]!=x for k,x in r.items()):raise ValueError('复核与原抽样键或判定冲突')
        if v['本轮多数意见']!=resolve(v['甲'],v['乙'],None if v['第三人']=='不适用' else v['第三人']):raise ValueError('多数意见错误')
        if v['决策路径']!=('双人一致' if v['甲']==v['乙'] else '第三人仲裁'):raise ValueError('决策路径错误')
        if v['判定一致']!=(('是' if v['历史判定']==v['本轮多数意见'] else '否') if v['纳入一致率']=='是' else '不适用'):raise ValueError('一致性标注错误')
    return tally(votes)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--raw',type=Path,default=here/'rawdata.csv')
    ap.add_argument('--out',type=Path,default=here/'复算')
    ap.add_argument('--votes',type=Path,help='核对实际收回的逐人表决 CSV。只有完整回收后才能计算。')
    q=ap.parse_args();rr=load(q.raw);rows=draw(rr)
    if q.votes:
        with q.votes.open(encoding='utf-8-sig',newline='') as f:print(verify(rows,list(csv.DictReader(f))))
    else:materials(rr,rows,q.out)
if __name__=='__main__':main()
