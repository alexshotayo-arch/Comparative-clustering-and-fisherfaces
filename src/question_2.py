# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2, io, re, time, zipfile, base64, json
from pathlib import Path
from PIL import Image
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
from sklearn.metrics import confusion_matrix, accuracy_score
from IPython.display import display, clear_output

SUBJECTS = [1, 5, 10, 11, 13]
CONDITIONS = ['centerlight', 'glasses', 'happy', 'leftlight', 'noglasses', 'normal', 'rightlight', 'sad', 'sleepy', 'surprised']
WIDTH, HEIGHT = 80, 100
DEST = np.array([[24., 35.], [56., 35.]])
from itertools import combinations
N_RUNS = 120
OUT = Path('hw3_q2_results'); OUT.mkdir(exist_ok=True)

# %%
def align_face(image, points):
    p = np.asarray(points, dtype=float).reshape(2,2)
    if not np.isfinite(p).all() or p[0,0] >= p[1,0]:
        raise ValueError('Mark left eye then right eye in image coordinates.')
    if np.any(p < 0) or np.any(p[:,0] >= image.shape[1]) or np.any(p[:,1] >= image.shape[0]):
        raise ValueError('Anchor outside image.')
    dx, dy = p[1] - p[0]
    if np.hypot(dx,dy) < 5: raise ValueError('Eye anchors too close.')
    a, b = 32*dx/(dx*dx+dy*dy), 32*dy/(dx*dx+dy*dy)
    A = np.array([[a,b],[-b,a]])
    M = np.column_stack((A, DEST[0] - A@p[0]))
    assert np.allclose(p@A.T+M[:,2],DEST)
    return cv2.warpAffine(image, M, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT_101), M

def fit_features(X, y):
    mu = X.mean(axis=0)
    U, s, Vt = np.linalg.svd(X-mu, full_matrices=False)
    rank = int((s > s[0]*1e-10).sum())
    classes = np.unique(y); c = len(classes)
    d = min(rank, len(X)-c)
    if d < c-1: raise ValueError('Insufficient training rank.')
    P = Vt[:d].T
    Z = (X-mu)@P
    zm = Z.mean(axis=0)
    Sw = np.zeros((d,d)); Sb = np.zeros((d,d))
    for label in classes:
        z = Z[y==label]; m = z.mean(axis=0)
        Sw += (z-m).T@(z-m)
        delta = m-zm
        Sb += len(z)*np.outer(delta,delta)
    ridge = max(1e-8*np.trace(Sw)/d, 1e-10)
    eig, V = eigh(Sb, Sw+ridge*np.eye(d))
    F = P @ V[:, np.argsort(eig)[::-1][:c-1]]
    F /= np.maximum(np.linalg.norm(F,axis=0), 1e-15)
    return mu, {'PCA (4)': Vt[:c-1].T, 'Fisherfaces (4)': F,
                'PCA (30)': Vt[:min(30,rank)].T}

def nearest(train, train_y, test):
    return train_y[cdist(test,train,metric='sqeuclidean').argmin(axis=1)]

def compare_split(X,y,tr,te):
    start = time.perf_counter()
    mu, bases = fit_features(X[tr],y[tr])
    fit_ms = (time.perf_counter()-start)*1000
    output = {}
    for name,W in bases.items():
        t = time.perf_counter()
        pred = nearest((X[tr]-mu)@W, y[tr], (X[te]-mu)@W)
        output[name] = (pred,W.shape[1], (time.perf_counter()-t)*1000)
    return output, fit_ms, mu, bases

# %%
synthetic_img = np.zeros((100,100),dtype=np.uint8)
warped, M = align_face(synthetic_img, [[20,25],[60,40]])
assert warped.shape == (100,80)
rng = np.random.default_rng(42)
sy = np.repeat(np.arange(5),10)
SX = rng.normal(size=(50,60)) + rng.normal(size=(5,60))[sy]*3
tr = np.concatenate([np.where(sy==i)[0][:7] for i in range(5)])
te = np.setdiff1d(np.arange(50),tr)
outputs, _, _, bases = compare_split(SX,sy,tr,te)
assert all(len(p)==15 and np.isfinite(p).all() for p,_,_ in outputs.values())
assert bases['Fisherfaces (4)'].shape == (60,4)
print('PASS: alignment, PCA, Fisherfaces and nearest-neighbor pipeline on synthetic arrays.')
print('This test uses no Yale images; the following experiment uses the actual archive.')

# %%
import hashlib
ARCHIVE = Path('archive.zip')
if not ARCHIVE.exists():
    try:
        from google.colab import files
        uploaded = files.upload()
        candidates = [name for name in uploaded if name.lower().endswith('.zip')]
        if len(candidates) != 1: raise ValueError('Upload one ZIP archive.')
        ARCHIVE = Path(candidates[0])
    except ImportError:
        raise FileNotFoundError('Place archive.zip beside this notebook.')
all_raw = {}
with zipfile.ZipFile(ARCHIVE) as z:
    for name in z.namelist():
        if '/' in name: continue
        m = re.fullmatch(r'subject(\d{2})[._-]([a-z]+)(?:\.(?:gif|png|jpg|jpeg|pgm))?',name.lower())
        if not m: continue
        with Image.open(io.BytesIO(z.read(name))) as img:
            all_raw[int(m[1]),m[2]] = np.array(img.convert('L'))
assert len(all_raw)==165

def digest(a): return hashlib.sha256(a.tobytes()).hexdigest()
unique_subjects = [s for s in range(1,16) if len({digest(all_raw[s,c]) for c in CONDITIONS})==len(CONDITIONS)]
assert SUBJECTS == unique_subjects[:5]
keys = [(s,c) for s in SUBJECTS for c in CONDITIONS]
raw = {k:all_raw[k] for k in keys}
assert len({digest(im) for im in raw.values()})==50
print('Decoded',len(all_raw),'original root images; selected',len(raw),'distinct images.')
print('Eligible codes:',unique_subjects, '| selected:',SUBJECTS)
from collections import defaultdict
rejections=[]
for s in range(1,16):
    groups=defaultdict(list)
    for c in CONDITIONS: groups[digest(all_raw[s,c])].append(c)
    duplicate_groups=[' = '.join(v) for v in groups.values() if len(v)>1]
    rejections.append(dict(subject=s,distinct=len(groups),duplicate_groups='; '.join(duplicate_groups)))
audit=pd.DataFrame(rejections); audit.to_csv(OUT/'subject_audit.csv',index=False);display(audit)

# %%
columns = ['subject','condition','x_left','y_left','x_right','y_right']
anchor_rows = [[1, 'centerlight', 163.0, 122.3, 214.9, 122.3], [1, 'glasses', 157.0, 110.0, 208.8, 108.5], [1, 'happy', 155.4, 119.2, 205.7, 117.7], [1, 'leftlight', 158.5, 117.7, 207.2, 119.2], [1, 'noglasses', 170.7, 122.3, 222.5, 122.3], [1, 'normal', 157.0, 110.0, 208.8, 108.5], [1, 'rightlight', 163.0, 111.6, 213.3, 110.0], [1, 'sad', 155.4, 113.1, 205.7, 113.1], [1, 'sleepy', 160.0, 114.6, 210.3, 114.6], [1, 'surprised', 163.0, 103.9, 216.4, 103.9], [5, 'centerlight', 166.1, 105.5, 221.0, 110.0], [5, 'glasses', 161.5, 110.0, 210.3, 110.0], [5, 'happy', 163.0, 110.0, 213.3, 110.0], [5, 'leftlight', 161.5, 108.5, 211.8, 108.5], [5, 'noglasses', 167.6, 107.0, 219.4, 108.5], [5, 'normal', 161.5, 107.0, 214.9, 107.0], [5, 'rightlight', 166.1, 105.5, 217.9, 107.0], [5, 'sad', 163.0, 110.0, 213.3, 110.0], [5, 'sleepy', 163.0, 111.6, 214.9, 111.6], [5, 'surprised', 167.6, 105.5, 216.4, 107.0], [10, 'centerlight', 160.0, 122.3, 211.8, 120.7], [10, 'glasses', 150.9, 120.7, 207.2, 120.7], [10, 'happy', 146.3, 119.2, 196.6, 119.2], [10, 'leftlight', 152.4, 120.7, 202.7, 120.7], [10, 'noglasses', 140.2, 120.7, 193.5, 122.3], [10, 'normal', 143.2, 108.5, 196.6, 107.0], [10, 'rightlight', 152.4, 117.7, 204.2, 116.2], [10, 'sad', 147.8, 111.6, 196.6, 111.6], [10, 'sleepy', 146.3, 110.0, 196.6, 110.0], [10, 'surprised', 144.8, 105.5, 196.6, 105.5], [11, 'centerlight', 157.0, 125.3, 208.8, 126.8], [11, 'glasses', 157.0, 120.7, 210.3, 120.7], [11, 'happy', 163.0, 128.4, 214.9, 128.4], [11, 'leftlight', 149.3, 123.8, 201.1, 126.8], [11, 'noglasses', 152.4, 116.2, 207.2, 116.2], [11, 'normal', 167.6, 117.7, 216.4, 117.7], [11, 'rightlight', 161.5, 122.3, 213.3, 120.7], [11, 'sad', 170.7, 107.0, 221.0, 108.5], [11, 'sleepy', 153.9, 116.2, 204.2, 116.2], [11, 'surprised', 166.1, 105.5, 216.4, 105.5], [13, 'centerlight', 147.8, 137.5, 195.0, 136.0], [13, 'glasses', 158.5, 136.0, 207.2, 136.0], [13, 'happy', 161.5, 133.0, 211.8, 134.5], [13, 'leftlight', 144.8, 137.5, 198.1, 137.5], [13, 'noglasses', 163.0, 134.5, 207.2, 134.5], [13, 'normal', 161.5, 139.1, 210.3, 137.5], [13, 'rightlight', 149.3, 142.1, 195.0, 140.6], [13, 'sad', 161.5, 139.1, 210.3, 140.6], [13, 'sleepy', 160.0, 145.2, 210.3, 145.2], [13, 'surprised', 158.5, 133.0, 207.2, 134.5]]
anchors = pd.DataFrame(anchor_rows,columns=columns)
assert len(anchors)==50 and not anchors.duplicated(['subject','condition']).any()
anchors.to_csv(OUT/'anchors.csv',index=False)
# Plot every original with visually selected landmarks for review.
fig,axes=plt.subplots(5,10,figsize=(18,9))
for ax,(sid,cond) in zip(axes.flat,keys):
    row=anchors[(anchors.subject==sid)&(anchors.condition==cond)].iloc[0]
    ax.imshow(raw[sid,cond],cmap='gray')
    ax.scatter([row.x_left,row.x_right],[row.y_left,row.y_right],s=7,c='red')
    ax.set_title(f'{sid:02} {cond}',fontsize=8);ax.axis('off')
fig.tight_layout();fig.savefig(OUT/'anchor_review.png',dpi=140);plt.show()

from IPython.display import Image as NotebookImage
display(NotebookImage(filename=str(OUT/'anchor_review.png')))

# %%
aligned=[]; transforms=[]
for sid,cond in keys:
    row=anchors[(anchors.subject==sid)&(anchors.condition==cond)]
    assert len(row)==1
    pts=row[columns[2:]].to_numpy(float).reshape(2,2)
    im,M=align_face(raw[sid,cond],pts)
    aligned.append(im); transforms.append(M.ravel())
X=np.asarray(aligned,dtype=float).reshape(len(keys),-1)/255
labels=np.array([s for s,c in keys])
manifest=pd.DataFrame(keys,columns=['subject','condition'])
manifest=manifest.merge(anchors,on=['subject','condition'],validate='one_to_one')
for j in range(6):manifest[f'M{j}']=np.asarray(transforms)[:,j]
manifest.to_csv(OUT/'alignment_manifest.csv',index=False)
fig,ax=plt.subplots(3,5,figsize=(11,7))
for j,s in enumerate(SUBJECTS):
    i=keys.index((s,'normal')); a=manifest.iloc[i]
    ax[0,j].imshow(raw[s,'normal'],cmap='gray'); ax[0,j].set_title(f'Subject {s:02}')
    ax[1,j].imshow(raw[s,'normal'],cmap='gray'); ax[1,j].scatter([a.x_left,a.x_right],[a.y_left,a.y_right],c='red',s=10)
    ax[2,j].imshow(aligned[i],cmap='gray'); ax[2,j].scatter(DEST[:,0],DEST[:,1],c='red',s=10)
for a in ax.flat:a.axis('off')
fig.suptitle('Original / visually estimated eye centers / aligned crop'); fig.tight_layout()
fig.savefig(OUT/'alignment_examples.png',dpi=150); plt.show()
print('Aligned matrix:',X.shape)

from IPython.display import Image as NotebookImage
display(NotebookImage(filename=str(OUT/'alignment_examples.png')))

# %%
records=[]; predictions=[]; splits=[]
for seed, combination in enumerate(combinations(CONDITIONS,3)):
    test_conditions=set(combination)
    te=np.array([i for i,k in enumerate(keys) if k[1] in test_conditions]); tr=np.setdiff1d(np.arange(len(keys)),te)
    assert len(tr)==35 and len(te)==15
    splits.append({'seed':seed,'test_conditions':';'.join(sorted(test_conditions))})
    outputs,fit_ms,mu,bases=compare_split(X,labels,tr,te)
    for name,(pred,d,ms) in outputs.items():
        records.append({'seed':seed,'method':name,'features':d,'accuracy':accuracy_score(labels[te],pred),'projection_prediction_ms':ms,'shared_fit_ms':fit_ms})
        for i,p in zip(te,pred): predictions.append({'seed':seed,'method':name,'condition':keys[i][1],'actual':int(labels[i]),'predicted':int(p)})
    if seed==0: first_bases=bases
assert len(splits)==120 and all(r['features']==30 for r in records if r['method']=='PCA (30)')
trials=pd.DataFrame(records); preds=pd.DataFrame(predictions)
summary=trials.groupby('method',sort=False).agg(mean_accuracy=('accuracy','mean'),sd_accuracy=('accuracy','std'),mean_features=('features','mean'),mean_projection_prediction_ms=('projection_prediction_ms','mean')).reset_index()
trials.to_csv(OUT/'trials.csv',index=False); preds.to_csv(OUT/'predictions.csv',index=False); summary.to_csv(OUT/'summary.csv',index=False); pd.DataFrame(splits).to_csv(OUT/'splits.csv',index=False)
display(summary)
fig,ax=plt.subplots(figsize=(8,4));ax.bar(summary.method,summary.mean_accuracy,yerr=summary.sd_accuracy,capsize=5);ax.set_ylim(0,1.15);ax.set_ylabel('Mean held-out accuracy');ax.tick_params(axis='x',rotation=15);fig.tight_layout();fig.savefig(OUT/'accuracy.png',dpi=150);plt.show()
fig,axes=plt.subplots(1,2,figsize=(9,4))
for ax,name in zip(axes,['PCA (4)','Fisherfaces (4)']):
    rows=preds[preds.method==name]; cm=confusion_matrix(rows.actual,rows.predicted,labels=SUBJECTS)
    ax.imshow(cm,cmap='Blues');ax.set_xticks(range(5),SUBJECTS);ax.set_yticks(range(5),SUBJECTS);ax.set_title(name);ax.set_xlabel('Predicted code');ax.set_ylabel('Actual code')
    for i in range(5):
        for j in range(5):ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
fig.tight_layout();fig.savefig(OUT/'confusion.png',dpi=150);plt.show()
fig,axes=plt.subplots(2,4,figsize=(9,5))
for row,name in enumerate(['PCA (4)','Fisherfaces (4)']):
    for j in range(4):
        axes[row,j].imshow(first_bases[name][:,j].reshape(HEIGHT,WIDTH),cmap='gray');axes[row,j].axis('off');axes[row,j].set_title(f'{name} {j+1}')
fig.tight_layout();fig.savefig(OUT/'feature_images.png',dpi=150);plt.show()
print('All results saved in',OUT)

from IPython.display import Image as NotebookImage
display(NotebookImage(filename=str(OUT/'accuracy.png')))
display(NotebookImage(filename=str(OUT/'confusion.png')))
display(NotebookImage(filename=str(OUT/'feature_images.png')))
preds['correct']=preds.actual==preds.predicted
preds['group']=np.where(preds.condition.isin(['centerlight','leftlight','rightlight']),'Lighting',np.where(preds.condition.isin(['happy','sad','sleepy','surprised']),'Expression','Other'))
for field in ['condition','group','actual']:
    tab=preds.groupby([field,'method']).correct.agg(['sum','count','mean']).reset_index()
    tab.to_csv(OUT/f'by_{field}.csv',index=False);display(tab)
preds.to_csv(OUT/'predictions.csv',index=False)
assert len(preds)==5400
