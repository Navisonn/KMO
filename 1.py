import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.special import expit
from sklearn.base import clone, BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import BaggingClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, RandomizedSearchCV, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve, roc_auc_score, precision_recall_curve, auc, average_precision_score

seed = 42
np.random.seed(seed)
path = Path(".")
out = path / "lab2_results"
out.mkdir(exist_ok=True)

def read(name):
    if (path / name).exists():
        return pd.read_csv(path / name)
    with zipfile.ZipFile(path / "mai-ml-lab-2-fiit-2026.zip") as z:
        return pd.read_csv(z.open(name))

def save(name):
    plt.tight_layout()
    plt.savefig(out / (name + ".png"), dpi=130, bbox_inches="tight")
    plt.show()
    plt.close()

def table(d, name):
    print(d.to_string(index=False))
    d.to_csv(out / (name + ".csv"), index=False)

a = read("train_c.csv")
b = read("test_c.csv")
ex = read("ex_c.csv")
target = "LoanApproved"

print("Исходные размеры:", a.shape, b.shape)
print("Строки без ответа:", a[target].isna().sum())
a = a.dropna(subset=[target])
print("Дубли среди размеченных:", a.duplicated().sum())
a = a.drop_duplicates().reset_index(drop=True)
assert set(a[target]) == {0, 1}

def prep(d):
    d = d.drop(columns=[target, "ID"], errors="ignore").copy()
    t = pd.to_datetime(d.pop("ApplicationDate"), errors="coerce")
    d["year"] = t.dt.year
    d["month"] = t.dt.month
    d["dayofyear"] = t.dt.dayofyear
    for c in d.select_dtypes(exclude="number").columns:
        d[c] = d[c].fillna("__MISSING__").astype(str)
    return d

x = prep(a)
y = a[target].astype(int)
xt = prep(b).reindex(columns=x.columns)
cats = list(x.select_dtypes(exclude="number").columns)
nums = list(x.select_dtypes(include="number").columns)

xd, xh, yd, yh = train_test_split(x, y, test_size=0.2, stratify=y, random_state=seed)
xd, yd = xd.reset_index(drop=True), yd.reset_index(drop=True)
xh, yh = xh.reset_index(drop=True), yh.reset_index(drop=True)
x1, xv, y1, yv = train_test_split(xd, yd, test_size=0.25, stratify=yd, random_state=seed)
print("Разработка, обучение, валидация, финальный holdout:", len(xd), len(x1), len(xv), len(xh))

d = xd.assign(LoanApproved=yd)
print(d.describe(include="all").T.to_string())
print("Пропуски:", d.isna().sum().sort_values(ascending=False).to_string())
print("Доли классов:", yd.value_counts(normalize=True).to_dict())

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
sns.countplot(x=yd, ax=ax[0])
ax[0].set_title("LoanApproved")
d.isna().sum().sort_values(ascending=False).head(12).plot.bar(ax=ax[1])
ax[1].set_title("Пропуски")
save("eda_target_missing")

pairs = [("AnnualIncome", "MonthlyIncome"), ("CreditScore", "InterestRate"), ("LoanAmount", "MonthlyLoanPayment"), ("AnnualIncome", "TotalDebtToIncomeRatio")]
fig, ax = plt.subplots(2, 2, figsize=(12, 9))
for q, (c1, c2) in zip(ax.ravel(), pairs):
    sns.scatterplot(data=d, x=c1, y=c2, hue=target, alpha=0.4, s=15, ax=q)
save("eda_pairs")

fig, ax = plt.subplots(1, 3, figsize=(14, 4))
for q, c in zip(ax, ["CreditScore", "AnnualIncome", "TotalDebtToIncomeRatio"]):
    sns.boxplot(data=d, x=target, y=c, ax=q)
save("eda_numeric")

fig, ax = plt.subplots(1, len(cats), figsize=(4*len(cats), 4))
for q, c in zip(np.atleast_1d(ax), cats):
    pd.crosstab(d[c], d[target], normalize="index").plot.bar(stacked=True, ax=q, legend=False)
    q.set_title(c)
save("eda_categories")

c = d.select_dtypes(include="number").corr()
plt.figure(figsize=(17, 14))
sns.heatmap(c, cmap="coolwarm", center=0)
save("eda_corr")
print("Корреляции с ответом:", c[target].drop(target).abs().sort_values(ascending=False).head(10).to_dict())
print("Корреляция доходов:", c.loc["AnnualIncome", "MonthlyIncome"])
print("Вывод: классы близки по численности; числовые признаки различаются по масштабу и имеют пропуски. Доходы сильно связаны, а деревья не требуют стандартизации; коррелирующие признаки оставлены. Дубликаты удалены до разбиения. Дата разложена на числовые признаки. Для sklearn и числовых вариантов бустинга используем медианное заполнение с индикаторами пропусков и one-hot; CatBoost получает категории непосредственно и числовые NaN. Заполнение обучается только на тренировочной части.")

def proc():
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median", add_indicator=True), nums),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats)
    ], sparse_threshold=0)

p = proc()
u = p.fit_transform(x1)
v = p.transform(xv)
y1 = y1.to_numpy()
yv = yv.to_numpy()

def acc(y, z):
    return np.mean(np.asarray(y) == np.asarray(z))

def prec(y, z, pos=1):
    y, z = np.asarray(y), np.asarray(z)
    n = np.sum(z == pos)
    return float(np.sum((y == pos) & (z == pos)) / n) if n else 0.0

def rec(y, z, pos=1):
    y, z = np.asarray(y), np.asarray(z)
    n = np.sum(y == pos)
    return float(np.sum((y == pos) & (z == pos)) / n) if n else 0.0

def f1(y, z, pos=1):
    a, b = prec(y, z, pos), rec(y, z, pos)
    return 2*a*b/(a+b) if a+b else 0.0

def points(y, s):
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    if y.ndim != 1 or s.ndim != 1 or len(y) != len(s) or not len(y):
        raise ValueError("Нужны непустые одномерные массивы одинаковой длины")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(s).all():
        raise ValueError("Нужны бинарные метки и конечные оценки")
    i = np.argsort(-s, kind="mergesort")
    y, s = y[i], s[i]
    j = np.r_[np.flatnonzero(s[1:] != s[:-1]), len(s)-1]
    return np.cumsum(y == 1)[j], np.cumsum(y == 0)[j], s[j]

def area(x, y):
    return float(np.sum(np.diff(x)*(y[1:] + y[:-1])/2))

def roc(y, s):
    tp, fp, t = points(y, s)
    if tp[-1] == 0 or fp[-1] == 0:
        raise ValueError("ROC-AUC не определён при наличии только одного класса")
    f = np.r_[0., fp / fp[-1]]
    r = np.r_[0., tp / tp[-1]]
    return f, r, np.r_[np.inf, t], area(f, r)

def pr(y, s):
    tp, fp, t = points(y, s)
    if tp[-1] == 0:
        raise ValueError("PR-AUC не определён без положительных объектов")
    r = np.r_[0., tp/tp[-1]]
    q = np.r_[1., tp/(tp+fp)]
    return r, q, t, area(r, q)

def met(y, s, t=0.5):
    z = (np.asarray(s) >= t).astype(int)
    return {"Accuracy": acc(y,z), "Precision": prec(y,z), "Recall": rec(y,z), "F1": f1(y,z), "ROC-AUC": roc(y,s)[3], "PR-AUC": pr(y,s)[3]}

def check(y, s):
    z = (np.asarray(s) >= 0.5).astype(int)
    for pos in [0,1]:
        assert np.isclose(prec(y,z,pos), precision_score(y,z,pos_label=pos,zero_division=0))
        assert np.isclose(rec(y,z,pos), recall_score(y,z,pos_label=pos,zero_division=0))
        assert np.isclose(f1(y,z,pos), f1_score(y,z,pos_label=pos,zero_division=0))
    assert np.isclose(acc(y,z), accuracy_score(y,z))
    if len(np.unique(y)) == 2:
        a,b,t,c = roc(y,s)
        aa,bb,tt = roc_curve(y,s,drop_intermediate=False)
        assert np.allclose(a,aa) and np.allclose(b,bb)
        assert np.allclose(t[1:],tt[1:])
        assert np.isclose(c,roc_auc_score(y,s))
    if np.sum(y) > 0:
        a,b,t,c = pr(y,s)
        bb,aa,tt = precision_recall_curve(y,s)
        assert np.allclose(a[::-1],aa) and np.allclose(b[::-1],bb)
        assert np.allclose(t[::-1],tt)
        assert np.isclose(c,auc(aa,bb))

q = np.array([0,0,1,1])
for name,s in [("идеальные", q), ("обратные", 1-q), ("константа 0", np.zeros(4)), ("константа 1", np.ones(4)), ("совпадения", np.array([0.2,0.8,0.8,0.9]))]:
    check(q,s)
    print(name, met(q,s), "AP:", average_precision_score(q,s))
assert np.isclose(roc(q,q)[3],1)
assert np.isclose(roc(q,1-q)[3],0)
assert np.isclose(roc(q,np.ones(4))[3],0.5)
assert np.isclose(pr(q,np.ones(4))[3],0.75)
assert np.isclose(pr(q,np.array([0.2,0.8,0.8,0.9]))[3],11/12)
for q0,s in [(np.zeros(4),np.zeros(4)), (np.ones(4),np.zeros(4)), (np.ones(4),np.ones(4))]:
    check(q0,s)
    try:
        roc(q0,s)
    except ValueError as e:
        print(e)
    else:
        raise AssertionError("ROC для одного класса не должна вычисляться")
print("Precision и Recall при нулевом знаменателе равны 0. ROC-AUC требует оба класса. PR-AUC трапециями и AP различаются: AP использует ступенчатое взвешивание Precision приращениями Recall.")

class Bag:
    def __init__(self, n=50, size=1., feat=1., depth=5, random_state=42, base=None):
        self.n = n
        self.size = size
        self.feat = feat
        self.depth = depth
        self.random_state = random_state
        self.base = base

    def fit(self,x,y):
        x,y = np.asarray(x),np.asarray(y)
        self.classes_ = np.unique(y)
        r = np.random.default_rng(self.random_state)
        self.models = []
        self.cols = []
        s = np.zeros((len(y),len(self.classes_)))
        k = np.zeros(len(y),dtype=int)
        for i in range(self.n):
            j = r.choice(x.shape[1],max(1,int(x.shape[1]*self.feat)),replace=False)
            ii = r.integers(0,len(y),max(1,int(len(y)*self.size)))
            m = clone(self.base) if self.base is not None else DecisionTreeClassifier(max_depth=self.depth)
            if "random_state" in m.get_params():
                m.set_params(random_state=int(r.integers(0,2**31-1)))
            m.fit(x[ii][:,j],y[ii])
            self.models.append(m)
            self.cols.append(j)
            o = np.ones(len(y),dtype=bool)
            o[ii] = False
            if o.any():
                s[o] += self.probs(m,x[o][:,j])
                k[o] += 1
        self.oob_count_ = k
        self.oob_decision_function_ = np.full_like(s,np.nan)
        ok = k > 0
        self.oob_decision_function_[ok] = s[ok]/k[ok,None]
        self.oob_score_ = acc(y[ok],self.classes_[s[ok].argmax(axis=1)]) if ok.any() else np.nan
        self.oob_auc_ = roc_auc_score(y[ok],self.oob_decision_function_[ok,1]) if len(np.unique(y[ok])) == 2 and len(self.classes_) == 2 else np.nan
        return self

    def probs(self,m,x):
        z = np.zeros((len(x),len(self.classes_)))
        z[:,np.searchsorted(self.classes_,m.classes_)] = m.predict_proba(x)
        return z

    def predict_proba(self,x):
        x = np.asarray(x)
        return np.mean([self.probs(m,x[:,j]) for m,j in zip(self.models,self.cols)],axis=0)

    def predict(self,x):
        return self.classes_[self.predict_proba(x).argmax(axis=1)]

rows = []
for n in [10,30,60]:
    for size in [0.5,0.8,1.0]:
        t = time.perf_counter()
        m = Bag(n=n,size=size,feat=0.8,depth=6).fit(u,y1)
        sec = time.perf_counter()-t
        rows.append({"n":n,"size":size,"OOB Accuracy":m.oob_score_,"OOB AUC":m.oob_auc_,"coverage":np.mean(m.oob_count_>0),"valid AUC":roc_auc_score(yv,m.predict_proba(v)[:,1]),"fit seconds":sec})
d = pd.DataFrame(rows)
table(d,"bag_experiments")
fig,ax = plt.subplots(1,2,figsize=(11,4))
for size,g in d.groupby("size"):
    ax[0].plot(g.n,g["valid AUC"],"o-",label=str(size))
    ax[1].plot(g.n,g["OOB AUC"],"o-",label=str(size))
for q0 in ax:
    q0.set_xlabel("Количество деревьев")
    q0.legend(title="Размер bootstrap")
ax[0].set_title("Validation ROC-AUC")
ax[1].set_title("OOB ROC-AUC")
save("bag_graph")
print("Лучший опыт бэггинга:",d.loc[d["valid AUC"].idxmax()].to_dict())
print("Средний ROC-AUC по числу деревьев:",d.groupby("n")["valid AUC"].mean().to_dict())
print("Средний ROC-AUC по размеру bootstrap:",d.groupby("size")["valid AUC"].mean().to_dict())
print("Больше деревьев обычно повышает покрытие OOB и устойчивость усреднения; оптимальный размер bootstrap определяется экспериментом.")

rows = []
for name,m in [
    ("my",Bag(n=60,size=0.8,feat=0.8,depth=6,random_state=seed)),
    ("sklearn",BaggingClassifier(estimator=DecisionTreeClassifier(max_depth=6),n_estimators=60,max_samples=0.8,max_features=0.8,bootstrap=True,bootstrap_features=False,oob_score=True,random_state=seed,n_jobs=1))
]:
    t = time.perf_counter()
    m.fit(u,y1)
    sec = time.perf_counter()-t
    o = m.oob_decision_function_
    ok = np.isfinite(o).all(axis=1) & (o.sum(axis=1)>0)
    s = m.predict_proba(v)[:,1]
    rows.append({"model":name,"valid AUC":roc_auc_score(yv,s),"valid Accuracy":acc(yv,m.predict(v)),"OOB AUC":roc_auc_score(y1[ok],o[ok,1]),"OOB Accuracy":acc(y1[ok],o[ok].argmax(axis=1)),"OOB coverage":ok.mean(),"fit seconds":sec})
table(pd.DataFrame(rows),"bag_compare")
m = Bag(n=1,size=1.,feat=.8).fit(u,y1)
assert np.isnan(m.oob_decision_function_[m.oob_count_==0]).all()
assert np.allclose(m.predict_proba(v).sum(axis=1),1)
m2 = Bag(n=1,size=1.,feat=.8).fit(u,y1)
assert np.allclose(m.predict_proba(v),m2.predict_proba(v))

class Boost:
    def __init__(self,n=160,lr=0.05,depth=2,size=0.8,random_state=42,patience=None):
        self.n=n
        self.lr=lr
        self.depth=depth
        self.size=size
        self.random_state=random_state
        self.patience=patience

    def loss(self,y,z):
        return float(np.mean(np.logaddexp(0,z)-y*z))

    def fit(self,x,y,xv=None,yv=None):
        x,y=np.asarray(x),np.asarray(y,dtype=float)
        if len(np.unique(y))!=2 or not np.isin(y,[0,1]).all():
            raise ValueError("Нужны два класса 0 и 1")
        r=np.random.default_rng(self.random_state)
        p=np.clip(y.mean(),1e-12,1-1e-12)
        self.start=np.log(p/(1-p))
        self.trees=[]
        self.train_loss_=[]
        self.valid_loss_=[]
        self.best_iteration_=0
        best=np.inf
        bad=0
        z=np.full(len(y),self.start)
        if xv is not None:
            xv,yv=np.asarray(xv),np.asarray(yv,dtype=float)
            zv=np.full(len(yv),self.start)
        for i in range(self.n):
            pp=expit(z)
            g=y-pp
            ii=r.choice(len(y),max(1,int(len(y)*self.size)),replace=False)
            t=DecisionTreeRegressor(max_depth=self.depth,random_state=int(r.integers(0,2**31-1)))
            t.fit(x[ii],g[ii])
            j=t.apply(x[ii])
            w=np.bincount(j,weights=g[ii],minlength=t.tree_.node_count)
            h=np.bincount(j,weights=pp[ii]*(1-pp[ii]),minlength=t.tree_.node_count)
            val=np.divide(w,h,out=np.zeros_like(w),where=h>1e-12)
            val=np.clip(val,-10,10)
            self.trees.append((t,val))
            z+=self.lr*val[t.apply(x)]
            self.train_loss_.append(self.loss(y,z))
            if xv is not None:
                zv+=self.lr*val[t.apply(xv)]
                l=self.loss(yv,zv)
                self.valid_loss_.append(l)
                if l<best-1e-10:
                    best=l
                    self.best_iteration_=i+1
                    bad=0
                else:
                    bad+=1
                if self.patience is not None and bad>=self.patience:
                    break
        if xv is not None and self.patience is not None:
            self.trees=self.trees[:self.best_iteration_]
        else:
            self.best_iteration_=len(self.trees)
        return self

    def decision_function(self,x):
        x=np.asarray(x)
        z=np.full(len(x),self.start)
        for t,val in self.trees:
            z+=self.lr*val[t.apply(x)]
        return z

    def predict_proba(self,x):
        p=expit(self.decision_function(x))
        return np.column_stack([1-p,p])

    def predict(self,x):
        return (self.decision_function(x)>=0).astype(int)

rows=[]
for depth in [1,2,3]:
    for lr in [0.03,0.1]:
        for size in [0.6,1.0]:
            t=time.perf_counter()
            m=Boost(n=160,depth=depth,lr=lr,size=size,patience=20).fit(u,y1,v,yv)
            rows.append({"depth":depth,"lr":lr,"size":size,"best trees":len(m.trees),"valid AUC":roc_auc_score(yv,m.predict_proba(v)[:,1]),"fit seconds":time.perf_counter()-t})
d=pd.DataFrame(rows)
table(d,"boost_experiments")
fig,ax=plt.subplots(1,3,figsize=(13,4))
for q0,k in zip(ax,["depth","lr","size"]):
    d.groupby(k)["valid AUC"].mean().plot(marker="o",ax=q0)
    q0.set_title("Средний ROC-AUC: "+k)
save("boost_params")
z=d.loc[d["valid AUC"].idxmax()]
print("Лучший опыт бустинга:",z.to_dict())
for k in ["depth","lr","size"]:
    print("Средний ROC-AUC по",k,d.groupby(k)["valid AUC"].mean().to_dict())
m=Boost(n=220,depth=int(z.depth),lr=float(z.lr),size=float(z["size"]),patience=20).fit(u,y1,v,yv)
plt.figure(figsize=(8,5))
plt.plot(np.arange(1,len(m.train_loss_)+1),m.train_loss_,label="train")
plt.plot(np.arange(1,len(m.valid_loss_)+1),m.valid_loss_,label="validation")
plt.axvline(m.best_iteration_,ls="--",label="best")
plt.xlabel("Итерация")
plt.ylabel("Logloss")
plt.legend()
save("boost_learning")
assert len(m.trees)==m.best_iteration_
assert np.isclose(m.loss(yv,m.decision_function(v)),m.valid_loss_[m.best_iteration_-1])
assert np.isfinite(m.predict_proba(v)).all()

rows=[]
for name,m in [
    ("my",Boost(n=160,lr=0.05,depth=2,size=0.8)),
    ("sklearn",GradientBoostingClassifier(n_estimators=160,learning_rate=0.05,max_depth=2,subsample=0.8,random_state=seed))
]:
    t=time.perf_counter()
    m.fit(u,y1)
    sec=time.perf_counter()-t
    rows.append({"model":name,**met(yv,m.predict_proba(v)[:,1]),"fit seconds":sec})
table(pd.DataFrame(rows),"boost_compare")
print("Сравнение выполнено с одинаковыми числом деревьев, глубиной, learning rate и долей объектов. В своей реализации используются антиградиент y-p и ньютоновские значения листьев; отличия возможны из-за выбора подвыборок и разбиений.")

print("Собственные алгоритмы и граничные тесты завершены")

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
import optuna

print("Основная метрика — ROC-AUC: она оценивает ранжирование положительных объектов выше отрицательных независимо от выбранного порога; это метрика соревнования. Дополнительно сравниваем Precision, Recall, F1, PR-AUC и время.")

class Cat(ClassifierMixin,BaseEstimator):
    def __init__(self,iterations=150,depth=5,learning_rate=0.07,random_state=42):
        self.iterations=iterations
        self.depth=depth
        self.learning_rate=learning_rate
        self.random_state=random_state

    def fit(self,x,y):
        self.m_=CatBoostClassifier(iterations=self.iterations,depth=self.depth,learning_rate=self.learning_rate,l2_leaf_reg=5,loss_function="Logloss",verbose=False,cat_features=list(x.select_dtypes(exclude="number").columns),random_seed=self.random_state,thread_count=2,allow_writing_files=False)
        self.m_.fit(x,y)
        self.classes_=self.m_.classes_
        return self

    def predict_proba(self,x):
        return self.m_.predict_proba(x)

    def predict(self,x):
        return self.m_.predict(x).reshape(-1)

def make(name,s=42):
    if name=="CatBoost":
        return Cat(random_state=s)
    if name=="LightGBM":
        m=LGBMClassifier(n_estimators=150,max_depth=5,num_leaves=24,learning_rate=0.07,verbosity=-1,random_state=s,n_jobs=2)
    elif name=="XGBoost":
        m=XGBClassifier(n_estimators=150,max_depth=5,learning_rate=0.07,subsample=0.8,colsample_bytree=0.8,eval_metric="logloss",tree_method="hist",random_state=s,n_jobs=2)
    else:
        m=GradientBoostingClassifier(n_estimators=150,max_depth=3,learning_rate=0.07,random_state=s)
    return Pipeline([("prep",proc()),("model",m)])

names=["sklearn","LightGBM","XGBoost","CatBoost"]
cv=list(StratifiedKFold(n_splits=3,shuffle=True,random_state=seed).split(xd,yd))
rows=[]
for i,(ii,jj) in enumerate(cv):
    for name in names:
        m=make(name)
        t=time.perf_counter()
        m.fit(xd.iloc[ii],yd.iloc[ii])
        sec=time.perf_counter()-t
        t=time.perf_counter()
        s=m.predict_proba(xd.iloc[jj])[:,1]
        predsec=time.perf_counter()-t
        rows.append({"model":name,"fold":i+1,**met(yd.iloc[jj],s),"fit seconds":sec,"predict seconds":predsec})
        print(name,i+1,rows[-1]["ROC-AUC"],flush=True)
d=pd.DataFrame(rows)
table(d,"libraries_folds")
g=d.groupby("model").agg({c:["mean","std"] for c in ["ROC-AUC","PR-AUC","Precision","Recall","F1","Accuracy","fit seconds","predict seconds"]})
g.columns=[" ".join(c) for c in g.columns]
g=g.sort_values("ROC-AUC mean",ascending=False)
table(g.reset_index(),"libraries_summary")
plt.figure(figsize=(8,4))
plt.errorbar(g.index,g["ROC-AUC mean"],yerr=g["ROC-AUC std"],fmt="o",capsize=4)
plt.ylabel("ROC-AUC, среднее ± std")
save("libraries_comparison")
name=g.index[0]
print("Выбрана модель:",name,"средний ROC-AUC:",g.iloc[0]["ROC-AUC mean"])
print("Наиболее быстрая при обучении:",g["fit seconds mean"].idxmin())
print("Наиболее быстрая при предсказании:",g["predict seconds mean"].idxmin())
print("Наименьший разброс ROC-AUC:",g["ROC-AUC std"].idxmin())
print("Сравнение выполнено на одинаковых трёх фолдах. XGBoost использует гистограммы и регуляризованные веса листьев, LightGBM растит дерево по листьям, CatBoost обрабатывает категории встроенными статистиками, sklearn строит классический градиентный бустинг. Различия качества и времени отражены в таблице; выбор сделан только по среднему ROC-AUC.")

if name=="CatBoost":
    space={"iterations":[100,150,250],"depth":[4,5,7],"learning_rate":[0.03,0.07,0.1]}
    gs={"iterations":[150,250],"depth":[5,7],"learning_rate":[0.03,0.07]}
else:
    space={"model__n_estimators":[100,150,250],"model__max_depth":[2,3,5],"model__learning_rate":[0.03,0.07,0.1]}
    gs={"model__n_estimators":[150,250],"model__max_depth":[3,5],"model__learning_rate":[0.03,0.07]}
print("Пространство поиска:",space)
print("Обоснование: число деревьев задаёт объём ансамбля, глубина — сложность базовых моделей, learning_rate — размер поправки. У каждого метода бюджет 8 проверок конфигураций, 3 стратифицированных фолда и ROC-AUC.")

rows=[]
m=make(name)
def result(n,params,score,count,sec,unique=None):
    rows.append({"method":n,"params":params,"CV AUC":float(score),"configurations":count,"unique configurations":count if unique is None else unique,"search seconds":sec})
    print(rows[-1],flush=True)

t=time.perf_counter()
s=GridSearchCV(m,gs,cv=cv,scoring="roc_auc",n_jobs=1,refit=False,error_score="raise")
s.fit(xd,yd)
result("GridSearch",s.best_params_,s.best_score_,len(s.cv_results_["params"]),time.perf_counter()-t)
pd.DataFrame(s.cv_results_).to_csv(out/"grid_trials.csv",index=False)

t=time.perf_counter()
s=RandomizedSearchCV(m,space,n_iter=8,cv=cv,scoring="roc_auc",random_state=seed,n_jobs=1,refit=False,error_score="raise")
s.fit(xd,yd)
result("RandomSearch",s.best_params_,s.best_score_,len(s.cv_results_["params"]),time.perf_counter()-t)
pd.DataFrame(s.cv_results_).to_csv(out/"random_trials.csv",index=False)

optuna.logging.set_verbosity(optuna.logging.WARNING)
def obj(trial):
    p={k:trial.suggest_categorical(k,v) for k,v in space.items()}
    mm=make(name).set_params(**p)
    return cross_val_score(mm,xd,yd,cv=cv,scoring="roc_auc",n_jobs=1,error_score="raise").mean()

t=time.perf_counter()
st=optuna.create_study(direction="maximize",sampler=optuna.samplers.TPESampler(seed=seed,n_startup_trials=3))
st.optimize(obj,n_trials=8)
result("Optuna",st.best_params,st.best_value,len(st.trials),time.perf_counter()-t,len({tuple(sorted(t.params.items())) for t in st.trials}))
st.trials_dataframe().to_csv(out/"optuna_trials.csv",index=False)

base={"method":"baseline","params":{},"CV AUC":float(g.loc[name,"ROC-AUC mean"]),"configurations":1,"unique configurations":1,"search seconds":0.0}
rows.append(base)
d=pd.DataFrame(rows)
table(d,"search_compare")
plt.figure(figsize=(8,4))
sns.barplot(data=d,x="method",y="CV AUC")
plt.ylim(max(0,d["CV AUC"].min()-0.05),1)
save("search_comparison")
best=max(rows,key=lambda r:r["CV AUC"])
print("Лучшая конфигурация по CV:",best)

m=make(name).set_params(**best["params"])
m.fit(xd,yd)
s=m.predict_proba(xh)[:,1]
check(yh.to_numpy(),s)
print("Единственная финальная оценка на отложенных данных:",met(yh,s))
table(pd.DataFrame([met(yh,s)]),"holdout_metrics")
pp_sk, rr_sk, _ = precision_recall_curve(yh,s)
print("Проверка по sklearn:",{"Accuracy":accuracy_score(yh,s>=0.5),"Precision":precision_score(yh,s>=0.5,zero_division=0),"Recall":recall_score(yh,s>=0.5,zero_division=0),"F1":f1_score(yh,s>=0.5,zero_division=0),"ROC-AUC":roc_auc_score(yh,s),"PR-AUC":auc(rr_sk,pp_sk),"AP":average_precision_score(yh,s)})

i,j,t,c=roc(yh,s)
r,q,t,ap=pr(yh,s)
rr,qq,tt=precision_recall_curve(yh,s)
print("PR-AUC трапециями:",ap,"sklearn auc:",auc(qq,rr),"Average Precision:",average_precision_score(yh,s))
print("ROC-AUC и PR-кривая рассчитаны с группировкой одинаковых оценок и сортировкой O(n log n).")
fig,ax=plt.subplots(1,2,figsize=(11,4))
ax[0].plot(i,j,label=f"ROC-AUC={c:.4f}")
ax[0].plot([0,1],[0,1],"--")
ax[0].set(xlabel="FPR",ylabel="TPR")
ax[1].plot(r,q,label=f"PR-AUC={ap:.4f}")
ax[1].axhline(yh.mean(),ls="--")
ax[1].set(xlabel="Recall",ylabel="Precision")
for q0 in ax:
    q0.legend()
save("final_curves")

m=make(name).set_params(**best["params"])
m.fit(x1,y1)
sv=m.predict_proba(xv)[:,1]
ts=np.linspace(0,1,101)
fs=np.array([f1(yv,sv>=t) for t in ts])
sk=np.array([f1_score(yv,sv>=t,zero_division=0) for t in ts])
assert np.allclose(fs,sk)
plt.figure(figsize=(8,4))
plt.plot(ts,fs,label="F1")
plt.axvline(ts[fs.argmax()],ls="--",label="best validation threshold")
plt.xlabel("Порог")
plt.legend()
save("f1_threshold")
print("Максимум F1 на валидации:",fs.max(),"порог:",ts[fs.argmax()])
print("Порог не используется при формировании вероятностей для ROC-AUC.")

m=make(name).set_params(**best["params"])
m.fit(x,y)
s=m.predict_proba(xt)[:,1]
assert len(s)==len(b) and np.isfinite(s).all() and ((s>=0)&(s<=1)).all()
sub=pd.DataFrame({"ID":b["ID"],target:s})
assert sub.columns.tolist()==ex.columns.tolist()
assert sub["ID"].is_unique and set(sub["ID"])==set(ex["ID"])
sub.to_csv("lab2_submission_complete.csv",index=False)
print(sub.head().to_string(index=False))
print("CSV создан:",sub.shape)
