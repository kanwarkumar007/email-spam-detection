"""Reproducible offline reference calculation. Only the standard library is needed."""
import re, math, csv, json, random, zipfile, statistics
from pathlib import Path
from collections import Counter, defaultdict

def normalize(s):
    return ' '.join(s.lower().split())

def read_data():
    with zipfile.ZipFile('data/uci.zip') as z:
        raw=z.read('SMSSpamCollection')
        Path('data/SMSSpamCollection').write_bytes(raw)
        Path('data/uci_readme.txt').write_bytes(z.read('readme'))
    return [s.partition('\t')[::2] for s in raw.decode('utf8').splitlines()]

def clean(rows):
    groups=defaultdict(list)
    audit=Counter(raw=len(rows),missing=0,invalid=0,conflicting_rows=0,duplicates=0)
    for i,(label,text) in enumerate(rows,1):
        label=normalize(label)
        key=normalize(text)
        if not label or not key:
            audit['missing']+=1
        elif label not in ('ham','spam'):
            audit['invalid']+=1
        else:
            groups[key].append((i,label,key))
    kept=[]
    for g in groups.values():
        if len({r[1] for r in g})>1:
            audit['conflicting_rows']+=len(g)
        else:
            audit['duplicates']+=len(g)-1
            kept.append(g[0])
    audit['kept']=len(kept)
    return kept,dict(audit)

def split(rows):
    rng=random.Random(42)
    train,test=[],[]
    for c in ['ham','spam']:
        group=[r for r in rows if r[1]==c]
        rng.shuffle(group)
        n=round(len(group)*.2)
        test.extend(group[:n])
        train.extend(group[n:])
    return train,test

def counts(s):
    return Counter(re.findall(r'(?u)\b\w\w+\b', normalize(s)))

def vector(s,idf):
    v={k:n*idf[k] for k,n in counts(s).items() if k in idf}
    norm=math.sqrt(sum(x*x for x in v.values())) or 1
    return {k:x/norm for k,x in v.items()}

def fit(train):
    df=Counter()
    for _,_,s in train:
        df.update(counts(s).keys())
    idf={k:1+math.log((1+len(train))/(1+n)) for k,n in df.items()}
    weights=[Counter(),Counter()]
    sizes=[0,0]
    for _,c,s in train:
        i=int(c=='spam')
        weights[i].update(vector(s,idf))
        sizes[i]+=1
    alpha=.1
    totals=[sum(w.values())+alpha*len(idf) for w in weights]
    odds={k:math.log((weights[1][k]+alpha)/totals[1])-math.log((weights[0][k]+alpha)/totals[0]) for k in idf}
    return dict(idf=idf,odds=odds,bias=math.log(sizes[1]/sizes[0]))

def score(s,model):
    x=vector(s,model['idf'])
    return model['bias']+sum(v*model['odds'][k] for k,v in x.items())

def save(name,header,rows):
    with open(name,'w',newline='',encoding='utf8') as f:
        w=csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

if __name__=='__main__':
    Path('results').mkdir(exist_ok=True)
    raw=read_data()
    rows,audit=clean(raw)
    train,test=split(rows)
    assert not {r[2] for r in train}&{r[2] for r in test}
    save('data/cleaned.csv',['line','label','text'],rows)
    save('results/split.csv',['line','set'],[(r[0],name) for name,part in [('train',train),('test',test)] for r in part])
    model=fit(train)
    Path('results/model.json').write_text(json.dumps(model),encoding='utf8')
    pred=[(i,c,'spam' if score(s,model)>0 else 'ham',score(s,model)) for i,c,s in test]
    save('results/predictions.csv',['line','actual','predicted','log_odds'],pred)
    cm=Counter((c,p) for _,c,p,_ in pred)
    tn,fp,fn,tp=[cm[a,b] for a in ['ham','spam'] for b in ['ham','spam']]
    stats=dict(audit=audit,train=len(train),test=len(test),features=len(model['idf']),tn=tn,fp=fp,fn=fn,tp=tp,accuracy=(tn+tp)/len(test),precision=tp/(tp+fp),recall=tp/(tp+fn),f1=2*tp/(2*tp+fp+fn),baseline=(tn+fp)/len(test))
    charts=[]
    for name,func in [('Messages',len),('Median characters',lambda v:statistics.median(map(len,v))),('Median words',lambda v:statistics.median(len(s.split()) for s in v)),('Contains a digit (%)',lambda v:round(100*sum(any(k.isdigit() for k in s) for s in v)/len(v),1)),('Contains ! (%)',lambda v:round(100*sum('!' in s for s in v)/len(v),1))]:
        charts.append([name,*[func([s for _,y,s in train if y==c]) for c in ['ham','spam']]])
    stats['training_eda']=charts
    print(stats)
    Path('results/metrics.json').write_text(json.dumps(stats,indent=2))
    save('results/eda.csv',['measure','ham','spam'],charts)
    for c in ['ham','spam']:
        print(c,Counter(k for _,y,s in train if y==c for k in counts(s) if k.isalpha() and len(k)>3).most_common(8))
    for a,b in [('spam','ham'),('ham','spam')]:
        print([(i,s[:55]) for (i,c,p,_),(_,_,s) in zip(pred,test) if (c,p)==(a,b)][:3])
