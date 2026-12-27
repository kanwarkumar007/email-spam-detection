from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
import sklearn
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


from urllib.request import urlretrieve
Path("data").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)
if not Path("data/uci.zip").exists():
    urlretrieve("https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip","data/uci.zip")
raw=read_data()

print("Shape", (len(raw),2))
for j,name in enumerate(["label","text"]):
    print(name, type(raw[0][j]).__name__, "empty",sum(not r[j].strip() for r in raw))
print(Counter(y for y,s in raw))
for y,s in raw[:5]: print(y,s[:65])
print("Exact duplicate rows",len(raw)-len(set(raw)))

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

def save(name,header,rows):
    with open(name,'w',newline='',encoding='utf8') as f:
        w=csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


rows,audit=clean(raw)
print(audit)
print(Counter(y for _,y,s in rows))
save("data/cleaned.csv",["line","label","text"],rows)
assert len({s for _,_,s in rows})==len(rows)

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


train,test=split(rows)
print("Training",len(train),"Test",len(test))
assert not {r[2] for r in train}&{r[2] for r in test}
save("results/split.csv",["line","set"],[(i,name) for name,part in [("train",train),("test",test)] for i,_,_ in part])
for c in ["ham","spam"]:
    lengths=[len(s) for _,y,s in train if y==c]
    print(c,"character count: min / mean / median / max",min(lengths),round(statistics.mean(lengths),1),statistics.median(lengths),max(lengths))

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


portable=fit(train)
truth=[int(y=="spam") for _,y,s in test]
texts=[s for _,_,s in test]
offline=[int(score(s,portable)>0) for s in texts]
try:
    import sklearn
except ModuleNotFoundError as exc:
    if exc.name!="sklearn": raise
    sklearn=None
if sklearn:
    from sklearn.pipeline import make_pipeline
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.naive_bayes import MultinomialNB
    from joblib import dump
    pipeline=make_pipeline(TfidfVectorizer(),MultinomialNB(alpha=0.1))
    pipeline.fit([s for _,_,s in train],[int(y=="spam") for _,y,s in train])
    pred=pipeline.predict(texts).tolist()
    print("Scikit-learn",sklearn.__version__, "disagreements",sum(a!=b for a,b in zip(pred,offline)))
    assert pred==offline, "Review any prediction differences before using the reported scores."
    dump(pipeline,"results/spam_pipeline.joblib")
else:
    print("Offline Python reference run. Install scikit-learn and rerun to verify.")
    pred=offline
print("Vocabulary size",len(portable["idf"]))

if sklearn:
    from sklearn.metrics import classification_report, confusion_matrix
    print(classification_report(truth,pred,target_names=["ham","spam"],digits=4))
    print(confusion_matrix(truth,pred))
pairs=Counter(zip(truth,pred))
tn,fp,fn,tp=[pairs[i,j] for i in (0,1) for j in (0,1)]
print("            ham spam")
print("actual ham ",tn,fp)
print("actual spam",fn,tp)
for name,value in [("Always ham",(tn+fp)/len(test)),("Accuracy",(tn+tp)/len(test)),("Precision",tp/(tp+fp)),("Recall",tp/(tp+fn)),("F1",2*tp/(2*tp+fp+fn))]:
    print(name,format(value,".2%"))
save("results/notebook_predictions.csv",["line","truth","prediction"],[(r[0],y,p) for r,y,p in zip(test,truth,pred)])
for y in [0,1]:
    print("First misclassified line with actual label",y,next((r[0] for r,t,p in zip(test,truth,pred) if t==y and t!=p),None))

def classify(message):
    s=normalize(message)
    if not vector(s,portable["idf"]): return "Insufficient known words"
    flag=pipeline.predict([s])[0] if sklearn else score(s,portable)>0
    return "Spam" if flag else "Ham"
for s in ["Can we meet after class at the library?", "Free entry! You have won a cash prize. Call now to claim your reward"]:
    print(classify(s),s)