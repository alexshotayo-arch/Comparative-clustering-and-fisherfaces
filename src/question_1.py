# %%
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from sklearn.datasets import load_wine, load_iris
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from IPython.display import display
import sklearn

DATA = {'Wine': load_wine(), 'Iris': load_iris()}
K, N_RUNS, MAX_ITER = 3, 30, 300
METHODS = ['L1', 'L2', 'Mahalanobis', 'Cosine', 'Whitened cosine']
print('scikit-learn:', sklearn.__version__)
for name, d in DATA.items():
    print(name, d.data.shape, 'class counts:', np.bincount(d.target))


# %%
def unit_rows(A):
    norms = np.linalg.norm(A, axis=1, keepdims=True)
    if np.any(norms < 1e-12):
        raise ValueError('Cosine is undefined for zero-length data vectors.')
    return A / norms

def whiten(X):
    S = np.cov(X, rowvar=False)
    eigvals, U = np.linalg.eigh(S)
    floor = max(eigvals.max() * 1e-10, 1e-12)
    W = U / np.sqrt(np.maximum(eigvals, floor))
    return X @ W

def prepare(X, method):
    if method in ('Mahalanobis', 'Whitened cosine'):
        X = whiten(X)
    if method in ('Cosine', 'Whitened cosine'):
        X = unit_rows(X)
    return X

for name, d in DATA.items():
    X = StandardScaler().fit_transform(d.data)
    Z = whiten(X)
    print(name, 'max whitening covariance error:',
          np.max(np.abs(np.cov(Z, rowvar=False) - np.eye(X.shape[1]))))


# %%
def losses(X, C, method):
    if method == 'L1':
        return np.abs(X[:, None, :] - C[None, :, :]).sum(axis=2)
    if method in ('Cosine', 'Whitened cosine'):
        return np.clip(1 - X @ C.T, 0, 2)
    return ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)

def cluster(X, method, initial_indices, max_iter=MAX_ITER):
    C = X[initial_indices].copy()
    previous = None
    history = []
    converged = False
    for iteration in range(1, max_iter + 1):
        D = losses(X, C, method)
        labels = D.argmin(axis=1)
        history.append(float(D[np.arange(len(X)), labels].sum()))
        if previous is not None and np.array_equal(previous, labels) and len(np.unique(labels)) == len(C):
            converged = True
            break
        previous = labels.copy()
        candidates = iter(np.argsort(D.min(axis=1))[::-1])
        for j in range(len(C)):
            points = X[labels == j]
            if len(points) == 0:
                C[j] = X[next(candidates)]
            elif method == 'L1':
                C[j] = np.median(points, axis=0)
            else:
                center = points.mean(axis=0)
                if method in ('Cosine', 'Whitened cosine'):
                    norm = np.linalg.norm(center)
                    center = center / norm if norm > 1e-12 else points[0]
                C[j] = center
    D = losses(X, C, method)
    labels = D.argmin(axis=1)
    objective = float(D[np.arange(len(X)), labels].sum())
    return labels, iteration, objective, converged, history

def matched_accuracy(y, labels):
    # Cluster IDs are arbitrary; find the best one-to-one label matching.
    table = confusion_matrix(y, labels, labels=np.arange(K))
    row, col = linear_sum_assignment(-table)
    return table[row, col].sum() / len(y)


# %%
records, best_runs = [], {}
for name, d in DATA.items():
    X = StandardScaler().fit_transform(d.data)
    y = d.target
    for method in METHODS:
        Z = prepare(X, method)
        for seed in range(N_RUNS):
            idx = np.random.default_rng(seed).choice(len(Z), K, replace=False)
            start = time.perf_counter()
            labels, it, obj, converged, history = cluster(Z, method, idx)
            elapsed = (time.perf_counter() - start) * 1000
            records.append({'Dataset': name, 'Measure': method, 'Seed': seed,
                            'ARI': adjusted_rand_score(y, labels),
                            'NMI': normalized_mutual_info_score(y, labels),
                            'Accuracy': matched_accuracy(y, labels),
                            'Iterations': it, 'Time_ms': elapsed,
                            'Objective': obj, 'Converged': converged,
                            'Clusters': len(np.unique(labels))})
            key = (name, method)
            if key not in best_runs or obj < best_runs[key]['objective']:
                best_runs[key] = dict(labels=labels.copy(), objective=obj, seed=seed, history=history)
results = pd.DataFrame(records)
assert len(results) == len(DATA) * len(METHODS) * N_RUNS
assert results['Converged'].all() and (results['Clusters'] == K).all()
summary = results.groupby(['Dataset', 'Measure'], sort=False).agg(
    ARI_mean=('ARI','mean'), ARI_sd=('ARI','std'), NMI_mean=('NMI','mean'),
    Accuracy_mean=('Accuracy','mean'), Accuracy_sd=('Accuracy','std'),
    Iterations_mean=('Iterations','mean'), Time_ms_mean=('Time_ms','mean'),
    Converged=('Converged','sum')).reset_index()
print('Completed runs:', len(results))
display(summary.round(4))


# %%
for name in DATA:
    s = summary[summary.Dataset == name]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(s.Measure, s.ARI_mean, yerr=s.ARI_sd, capsize=4)
    ax.set_ylabel('Adjusted Rand index')
    ax.set_title(f'{name}: mean ARI across {N_RUNS} starts')
    ax.tick_params(axis='x', rotation=20)
    ax.axhline(0, linewidth=0.8)
    fig.tight_layout()
    plt.show()


# %%
for name, d in DATA.items():
    X2 = PCA(n_components=2).fit_transform(StandardScaler().fit_transform(d.data))
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True, sharey=True)
    for ax, label in zip(axes.flat, ['Actual classes'] + METHODS):
        yplot = d.target if label == 'Actual classes' else best_runs[name, label]['labels']
        # Align colors for visualization only.
        table = confusion_matrix(d.target, yplot, labels=np.arange(K))
        row, col = linear_sum_assignment(-table)
        mapping = dict(zip(col, row))
        yplot = np.array([mapping[i] for i in yplot])
        ax.scatter(X2[:,0], X2[:,1], c=yplot, cmap='viridis', s=20, alpha=.8, vmin=0, vmax=K-1)
        ax.set_title(label)
        ax.set_xlabel('PC1')
        ax.set_ylabel('PC2')
    fig.suptitle(name + ': representative clustering (PCA display only)')
    fig.tight_layout()
    plt.show()


# %%
for name in DATA:
    s = summary[summary.Dataset == name].sort_values('ARI_mean', ascending=False)
    winner = s.iloc[0]
    print(f'{name}: {winner.Measure} has highest mean ARI ({winner.ARI_mean:.4f}); '
          f'mean matched accuracy = {winner.Accuracy_mean:.1%}.')
    print(s[['Measure', 'ARI_mean', 'Accuracy_mean']].round(4).to_string(index=False))
    print()
# Export the measured values for the report (optional).
results.to_csv('HW3_Q1_trials.csv', index=False)
summary.to_csv('HW3_Q1_summary.csv', index=False)


# %%
def pooled_variant(X, idx, shrinkage=0.1, max_iter=300):
    C=X[idx].copy(); labels=losses(X,C,'L2').argmin(axis=1); seen=set()
    for it in range(1,max_iter+1):
        if len(np.unique(labels)) != K: return labels,it,False,'empty cluster'
        key=labels.tobytes()
        if key in seen: return labels,it,False,'cycle'
        seen.add(key)
        C=np.stack([X[labels==j].mean(axis=0) for j in range(K)])
        R=X-C[labels]; S=R.T@R/(len(X)-K)
        scale=max(np.trace(S)/S.shape[0],1e-12)
        S=(1-shrinkage)*S+shrinkage*scale*np.eye(S.shape[0])
        vals,U=np.linalg.eigh(S); W=U/np.sqrt(np.maximum(vals,1e-12))
        nxt=losses(X@W,C@W,'L2').argmin(axis=1)
        if np.array_equal(labels,nxt): return labels,it,True,'stable'
        labels=nxt
    return labels,it,False,'iteration limit'
rows=[]
for name,d in DATA.items():
    X=StandardScaler().fit_transform(d.data)
    for seed in range(N_RUNS):
        idx=np.random.default_rng(seed).choice(len(X),K,replace=False)
        lab,it,ok,status=pooled_variant(X,idx)
        rows.append(dict(Dataset=name,Seed=seed,Accuracy=matched_accuracy(d.target,lab),ARI=adjusted_rand_score(d.target,lab),NMI=normalized_mutual_info_score(d.target,lab),Iterations=it,Converged=ok,Status=status))
pooled=pd.DataFrame(rows)
pooled_summary=pooled.groupby('Dataset').agg(Accuracy_mean=('Accuracy','mean'),Accuracy_sd=('Accuracy','std'),ARI_mean=('ARI','mean'),NMI_mean=('NMI','mean'),Converged=('Converged','sum')).reset_index()
results.to_csv('q1_trials.csv',index=False); summary.to_csv('q1_summary.csv',index=False)
pooled.to_csv('q1_pooled_trials.csv',index=False); pooled_summary.to_csv('q1_pooled_summary.csv',index=False)
display(pooled_summary); print(pooled.groupby(['Dataset','Status']).size())
print(pd.DataFrame(DATA['Wine'].data,columns=DATA['Wine'].feature_names).skew().abs().sort_values(ascending=False).head(3))


# %%
fig,axes=plt.subplots(1,3,figsize=(10,3.4),sharex=True,sharey=True)
d=DATA['Wine']; X2=PCA(n_components=2).fit_transform(StandardScaler().fit_transform(d.data))
for ax,name in zip(axes,['Actual classes','L1','Mahalanobis']):
    yy=d.target if name=='Actual classes' else best_runs['Wine',name]['labels']
    r,c=linear_sum_assignment(-confusion_matrix(d.target,yy,labels=np.arange(K))); mp=dict(zip(c,r))
    ax.scatter(X2[:,0],X2[:,1],c=[mp[i] for i in yy],cmap='viridis',s=12,vmin=0,vmax=2)
    ax.set_title(name);ax.set_xlabel('PC1')
axes[0].set_ylabel('PC2');fig.tight_layout();fig.savefig('q1_scatter.png',dpi=180);plt.show()
