# Clickbait Detection Notebook — Code Explanation (Taglish)

Line-by-line explanation ng buong notebook. I-open mo 'to side-by-side sa Colab habang nag-aaral ka o gumagawa ng report.

---

## §1 — Setup (Imports)

```python
import re               # regular expressions — pang-clean ng text (e.g., split into words)
import random           # random number generation
import numpy as np      # numerical computing — arrays, math
import pandas as pd     # data manipulation — CSVs, DataFrames
import matplotlib.pyplot as plt   # plotting — graphs, charts
import seaborn as sns   # mas magandang plots — built on top of matplotlib
from collections import Counter   # counting words/items

from sklearn.model_selection import train_test_split   # for splitting data
from sklearn.feature_extraction.text import TfidfVectorizer   # for TF-IDF
from sklearn.linear_model import LogisticRegression   # MODEL 1
from sklearn.metrics import (   # evaluation metrics
    f1_score, accuracy_score, precision_score, recall_score,
    classification_report, confusion_matrix
)

import torch              # PyTorch framework
import torch.nn as nn     # neural network layers
from torch.utils.data import Dataset, DataLoader   # data feeding utilities
```

**Purpose:** I-load lahat ng libraries na gagamitin natin sa buong notebook.

```python
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
```

**Purpose:** **Reproducibility** — kapag nag-set ka ng seed, every time mong i-run yung notebook, **pareho** ang results. Without this, iba-iba ang random number sa bawat run.

```python
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Device:', device)
```

**Purpose:** Check kung may GPU. Kapag may GPU, mas mabilis ang training. Kapag wala, mag-fall back sa CPU.

---

## §2 — Load the Dataset

```python
from google.colab import files
uploaded = files.upload()
```

**Purpose:** Mag-pop up ng file picker sa Colab para makapag-upload ka ng `clickbait_data.csv`.

```python
df = pd.read_csv('clickbait_data.csv')
print('Shape:', df.shape)
print('Missing values:', df.isnull().sum().sum())
print('Duplicates:', df.duplicated().sum())
df.head()
```

**Purpose:**
- `pd.read_csv(...)` — basahin ang CSV file at i-store sa DataFrame `df`
- `df.shape` — ipakita kung ilang rows at columns (32000 rows, 2 columns)
- `df.isnull().sum().sum()` — bilangin missing values (dapat 0)
- `df.duplicated().sum()` — bilangin duplicates (dapat 0)
- `df.head()` — ipakita first 5 rows para makita ang structure

---

## §3 — Exploratory Data Analysis (EDA)

### Cell 1: Class Distribution + Headline Length

```python
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
```
**Purpose:** Gumawa ng figure with 2 subplots side-by-side, size 12x4 inches.

```python
df['clickbait'].value_counts().plot(kind='bar', ax=ax[0], color=['#4C72B0', '#DD8452'])
ax[0].set_title('Class Distribution')
ax[0].set_xticklabels(['Non-Clickbait (0)', 'Clickbait (1)'], rotation=0)
ax[0].set_ylabel('Count')
```
**Purpose:** Gumawa ng bar chart ng class distribution (ilang clickbait vs non-clickbait). Kung halos pareho ang dalawang bars → balanced ang dataset.

```python
df['word_count'] = df['headline'].str.split().str.len()
```
**Purpose:** Magdagdag ng bagong column `word_count` na may bilang ng words sa bawat headline.

```python
sns.histplot(data=df, x='word_count', hue='clickbait', bins=25,
             palette=['#4C72B0', '#DD8452'], ax=ax[1], element='step')
ax[1].set_title('Headline Length (words)')
```
**Purpose:** Histogram ng word count, colored by class. Gusto natin makita kung mas mahaba ba ang clickbait headlines kaysa non-clickbait.

```python
print(df.groupby('clickbait')['word_count'].describe())
```
**Purpose:** Statistics (mean, std, min, max) ng word count per class.

### Cell 2: Top Words per Class

```python
STOP = {'the','a','an','to','of',...}
```
**Purpose:** Set ng **stopwords** — common words na hindi naman informative (`the`, `a`, `is`, etc.). I-skip natin ito para ma-focus sa meaningful words.

```python
def tokenize_simple(text):
    return [w for w in re.findall(r"[a-zA-Z']+", str(text).lower()) if w not in STOP]
```
**Purpose:** Function na nag-break down ng text into words:
- `re.findall(r"[a-zA-Z']+", ...)` — kunin lahat ng sequences ng letters/apostrophes
- `.lower()` — gawing lowercase para hindi case-sensitive
- Filter out stopwords

```python
cb_words   = Counter(w for h in df[df.clickbait==1]['headline'] for w in tokenize_simple(h))
ncb_words  = Counter(w for h in df[df.clickbait==0]['headline'] for w in tokenize_simple(h))
```
**Purpose:** Bilangin lahat ng words separately for clickbait (`cb_words`) and non-clickbait (`ncb_words`).

```python
top_cb  = cb_words.most_common(20)
top_ncb = ncb_words.most_common(20)
```
**Purpose:** Kunin top 20 most frequent words per class.

```python
fig, ax = plt.subplots(1, 2, figsize=(14, 6))
ax[0].barh([w for w,_ in top_cb][::-1],  [c for _,c in top_cb][::-1],  color='#DD8452')
ax[0].set_title('Top 20 words — CLICKBAIT')
```
**Purpose:** Horizontal bar chart ng top 20 words. `[::-1]` ay para ma-reverse ang order (highest sa taas).

### Cell 3: Distinctive Words (Log-Odds Ratio)

```python
vocab = set(cb_words) | set(ncb_words)
total_cb, total_ncb = sum(cb_words.values()), sum(ncb_words.values())
```
**Purpose:** Combined vocabulary at total counts.

```python
rows = []
for w in vocab:
    c1, c0 = cb_words[w], ncb_words[w]
    if c1 + c0 < 30:
        continue
    p1 = (c1 + 1) / (total_cb  + len(vocab))
    p0 = (c0 + 1) / (total_ncb + len(vocab))
    rows.append((w, np.log(p1/p0), c1, c0))
```
**Purpose:** Compute **log-odds ratio** for each word. Ito ay nagsasabi kung anong words ay **distinctive** sa bawat class:
- `log(p1/p0) > 0` → mas common sa clickbait
- `log(p1/p0) < 0` → mas common sa non-clickbait
- `+1` sa numerator at `len(vocab)` sa denominator ay **smoothing** para iwas divide-by-zero
- `if c1 + c0 < 30: continue` — i-skip yung mga rare words

```python
lo = pd.DataFrame(rows, columns=['word','log_odds','cb_count','ncb_count'])
print('\nMost CLICKBAIT-y words:')
print(lo.sort_values('log_odds', ascending=False).head(15).to_string(index=False))
```
**Purpose:** I-sort by log-odds, ipakita top 15 most clickbait-y at most non-clickbait-y words.

### Cell 4: Pattern Check

```python
df['starts_digit'] = df['headline'].str.match(r'^\d')
df['has_question'] = df['headline'].str.contains(r'\?', regex=True)
df['has_you']      = df['headline'].str.contains(r'\b[Yy]ou\b', regex=True)
```
**Purpose:** Gumawa ng 3 boolean columns:
- `starts_digit` — nagsisimula ba sa number? (e.g., "21 Things...")
- `has_question` — may question mark ba?
- `has_you` — may "you" ba?

```python
patterns = df.groupby('clickbait')[['starts_digit','has_question','has_you']].mean()
print((patterns*100).round(1).astype(str) + '%')
```
**Purpose:** Average per class — i-show kung anong percentage ng headlines ang may bawat pattern. Eto magpapakita ng common clickbait patterns.

---

## §4 — Train / Validation / Test Split

```python
X = df['headline'].astype(str).values
y = df['clickbait'].values
```
**Purpose:**
- `X` = features (yung headlines)
- `y` = labels (0 or 1)

```python
X_trainval, X_test, y_trainval, y_test = train_test_split(
    X, y, test_size=0.15, stratify=y, random_state=SEED
)
```
**Purpose:** **Step 1** — i-split off ang 15% as test set:
- `test_size=0.15` — 15% test
- `stratify=y` — keep class balance sa parehong sets
- `random_state=SEED` — reproducible

```python
X_train, X_val, y_train, y_val = train_test_split(
    X_trainval, y_trainval,
    test_size=15/85, stratify=y_trainval, random_state=SEED
)
```
**Purpose:** **Step 2** — split ang remaining 85% into train (70%) at val (15%). Math: `15/85 ≈ 0.176` para ang 15% ng original ay mag-end sa val.

**Final result:** 70% train / 15% val / 15% test ✅

---

## §5 — Model 1: Logistic Regression on TF-IDF

```python
tfidf = TfidfVectorizer(
    lowercase=True,         # gawing lowercase ang lahat
    ngram_range=(1, 2),     # gamitin both unigrams (single words) at bigrams (word pairs)
    min_df=2,               # i-ignore words na lumalabas <2 times
    max_df=0.95,            # i-ignore words na lumalabas sa >95% ng documents
    sublinear_tf=True,      # log-scale ang term frequency (mas matatag)
)
```
**Purpose:** Setup ng **TF-IDF vectorizer**. Ang TF-IDF ay nagco-convert ng text into numerical features kung saan:
- Frequent words sa isang document = high score
- Common words sa lahat ng documents = low score

```python
Xtr_tfidf  = tfidf.fit_transform(X_train)
Xval_tfidf = tfidf.transform(X_val)
Xte_tfidf  = tfidf.transform(X_test)
```
**Purpose:**
- `.fit_transform(X_train)` — i-learn ang vocabulary FROM TRAINING DATA ONLY, then transform
- `.transform(X_val)` and `.transform(X_test)` — apply same vocabulary (no learning)

⚠️ **Important:** Hindi tayo nag-`fit` sa val/test para iwas **data leakage** — ang model ay dapat hindi nakakaalam ng val/test data habang nag-aaral.

```python
C_grid = [0.1, 0.5, 1.0, 2.0, 4.0, 8.0]
tuning = []
for C in C_grid:
    m = LogisticRegression(max_iter=1000, C=C, solver='liblinear').fit(Xtr_tfidf, y_train)
    val_f1 = f1_score(y_val, m.predict(Xval_tfidf))
    tuning.append((C, val_f1))
    print(f'  C={C:>4}  val F1 = {val_f1:.4f}')
```
**Purpose:** **Hyperparameter tuning** — try different values ng `C` (regularization parameter):
- Maliit `C` (0.1) = strong regularization (simpler model)
- Malaki `C` (8.0) = weak regularization (more complex model)
- I-train sa training set, evaluate sa **validation** set, save F1 score

```python
best_C = max(tuning, key=lambda t: t[1])[0]
print(f'\nBest C on validation: {best_C}')
```
**Purpose:** Pick yung `C` na may highest validation F1.

```python
logreg = LogisticRegression(max_iter=1000, C=best_C, solver='liblinear').fit(Xtr_tfidf, y_train)
y_pred_lr = logreg.predict(Xte_tfidf)
```
**Purpose:** Refit yung final model with best `C`, then predict sa **TEST set** (untouched until now).

```python
lr_results = {
    'accuracy':  accuracy_score(y_test, y_pred_lr),
    'precision': precision_score(y_test, y_pred_lr),
    'recall':    recall_score(y_test, y_pred_lr),
    'f1':        f1_score(y_test, y_pred_lr),
}
```
**Purpose:** Compute 4 metrics:
- **Accuracy** — % ng tamang predictions
- **Precision** — sa mga sinabing "clickbait", ilan ang tama?
- **Recall** — sa actual clickbait, ilan ang nahuli?
- **F1** — harmonic mean ng precision at recall (main metric)

```python
print('\n', classification_report(y_test, y_pred_lr,
      target_names=['non-clickbait','clickbait']))
```
**Purpose:** Detailed report per class.

### Confusion Matrix Cell

```python
cm = confusion_matrix(y_test, y_pred_lr)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ...)
```
**Purpose:** **Confusion matrix** — 2x2 table:
```
                Predicted
              non-CB  CB
True  non-CB  [TN]  [FP]
      CB      [FN]  [TP]
```
- TN = True Negatives (tamang "non-clickbait")
- FP = False Positives (sinabing clickbait pero hindi)
- FN = False Negatives (sinabing non-clickbait pero clickbait pala)
- TP = True Positives (tamang "clickbait")

### Top Features Cell

```python
feat_names = np.array(tfidf.get_feature_names_out())
coefs = logreg.coef_[0]
```
**Purpose:** Kunin ang feature names at corresponding coefficients ng LR model.

```python
top_pos_idx = np.argsort(coefs)[-20:][::-1]
top_neg_idx = np.argsort(coefs)[:20]
```
**Purpose:** I-sort coefficients, kunin top 20 highest (clickbait-y) at lowest (non-clickbait-y).

---

## §6 — Model 2: PyTorch with Embedding + Positional Encoding + Self-Attention

### §6.1 — Tokenizer & Vocabulary

```python
def tokenize(text):
    return re.findall(r"[a-zA-Z']+|\d+|[^\sa-zA-Z\d]", str(text).lower())
```
**Purpose:** Mag-break down ng text into tokens:
- `[a-zA-Z']+` — words
- `\d+` — numbers
- `[^\sa-zA-Z\d]` — punctuation

```python
PAD, UNK = '<pad>', '<unk>'
MIN_FREQ = 2
```
**Purpose:** Special tokens:
- `<pad>` — padding (para parehas-parehas ang length ng input)
- `<unk>` — unknown (para sa words na wala sa vocabulary)

```python
counter = Counter(tok for h in X_train for tok in tokenize(h))
itos = [PAD, UNK] + [w for w,c in counter.most_common() if c >= MIN_FREQ]
stoi = {w:i for i,w in enumerate(itos)}
vocab_size = len(itos)
```
**Purpose:**
- `counter` — bilangin lahat ng tokens sa training set
- `itos` (index-to-string) — list of unique tokens
- `stoi` (string-to-index) — dictionary na nagco-convert ng word to integer ID

⚠️ Vocab is built **from training data only** to prevent leakage.

```python
MAX_LEN = 30
def encode(text):
    ids = [stoi.get(t, stoi[UNK]) for t in tokenize(text)][:MAX_LEN]
    ids += [stoi[PAD]] * (MAX_LEN - len(ids))
    return ids
```
**Purpose:** Convert text to fixed-length sequence of IDs:
- I-tokenize, convert each token to its ID (use UNK for missing words)
- Truncate sa MAX_LEN (30 tokens)
- Pad with 0s kung mas maikli

### §6.2 — Dataset & DataLoader

```python
class HeadlineDataset(Dataset):
    def __init__(self, texts, labels):
        self.x = torch.tensor([encode(t) for t in texts], dtype=torch.long)
        self.y = torch.tensor(labels, dtype=torch.float32)
    def __len__(self):  return len(self.y)
    def __getitem__(self, i): return self.x[i], self.y[i]
```
**Purpose:** PyTorch Dataset — convert lists into tensors that the model can process. Required methods:
- `__len__` — total examples
- `__getitem__` — kunin ang isang example

```python
BATCH = 128
train_ds = HeadlineDataset(X_train, y_train)
val_ds   = HeadlineDataset(X_val,   y_val)
test_ds  = HeadlineDataset(X_test,  y_test)
train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True)
val_loader   = DataLoader(val_ds,   batch_size=BATCH)
test_loader  = DataLoader(test_ds,  batch_size=BATCH)
```
**Purpose:** Wrap datasets in DataLoaders na nag-bo-batch ng data:
- `batch_size=128` — process 128 headlines at a time
- `shuffle=True` sa training only — para hindi mag-memorize ng order

### §6.3 — Model Definition

```python
class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * -(np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))
    def forward(self, x):
        return x + self.pe[:, :x.size(1)]
```
**Purpose:** **Positional Encoding** — galing sa famous "Attention Is All You Need" paper. Bakit kailangan?
- Self-attention mechanism ay walang concept ng word order by default
- I-add natin positional info gamit sin/cos waves of different frequencies
- Result: each position gets a unique pattern that the model can learn to use

```python
class ClickbaitAttentionModel(nn.Module):
    def __init__(self, vocab_size, d_model=128, n_heads=4, ff=256, dropout=0.3, ...):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.pos   = SinusoidalPositionalEncoding(d_model, max_len)
        self.attn  = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn   = nn.Sequential(
            nn.Linear(d_model, ff), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(ff, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.drop  = nn.Dropout(dropout)
        self.out   = nn.Linear(d_model, 1)
```
**Purpose:** Model architecture (mga layers):
- `embed` — **Embedding layer** (vocab_size → 128-dim vectors)
- `pos` — Positional Encoding
- `attn` — **Multi-Head Self-Attention** (4 heads)
- `norm1`, `norm2` — Layer Normalization (stabilize training)
- `ffn` — Feed-Forward Network (128 → 256 → 128)
- `drop` — Dropout (regularization, prevent overfitting)
- `out` — Output layer (128 → 1 logit)

```python
def forward(self, x):
    pad_mask = (x == self.pad_idx)               # mark padding positions
    h = self.embed(x) * np.sqrt(self.embed.embedding_dim)   # scale embeddings
    h = self.pos(h)                               # add positional encoding
    h = self.drop(h)
    a, _ = self.attn(h, h, h, key_padding_mask=pad_mask, need_weights=False)
    h = self.norm1(h + a)                         # residual + norm
    h = self.norm2(h + self.ffn(h))               # residual + norm

    mask = (~pad_mask).unsqueeze(-1).float()
    pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
    return self.out(self.drop(pooled)).squeeze(-1)
```
**Purpose:** Forward pass (data flow through the model):
1. Identify padding positions (don't attend to them)
2. Convert IDs to vectors (embeddings)
3. Add positional information
4. Self-attention — bawat word "tumitingin" sa lahat ng ibang words
5. Residual connections + normalization (helps training)
6. Feed-forward layer
7. **Mean-pool** — average across non-padding positions to get one vector per headline
8. Linear layer → 1 logit (raw score)

### §6.4 — Training Loop

```python
EPOCHS = 8
LR = 1e-3
criterion = nn.BCEWithLogitsLoss()
optim = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
```
**Purpose:** Training setup:
- `EPOCHS=8` — mag-loop through training data 8 times
- `LR=1e-3` — learning rate (gaano kabilis mag-update)
- `BCEWithLogitsLoss` — Binary Cross-Entropy loss (for binary classification)
- `AdamW` — adaptive optimizer with weight decay

```python
@torch.no_grad()
def evaluate(loader):
    model.eval()
    preds, trues, losses = [], [], []
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        losses.append(criterion(logits, yb).item())
        preds.append((torch.sigmoid(logits) > 0.5).long().cpu().numpy())
        trues.append(yb.long().cpu().numpy())
    preds = np.concatenate(preds); trues = np.concatenate(trues)
    return np.mean(losses), accuracy_score(trues, preds), f1_score(trues, preds), preds, trues
```
**Purpose:** Evaluation function:
- `@torch.no_grad()` — don't track gradients (faster, less memory)
- `model.eval()` — turn off dropout (deterministic output)
- For each batch: predict, convert sigmoid to 0/1 with threshold 0.5
- Return loss, accuracy, F1

```python
import copy
history = {'train_loss': [], 'val_loss': [], 'val_acc': [], 'val_f1': []}
best_val_f1 = -1.0
best_state  = None
best_epoch  = 0
```
**Purpose:** Setup tracking variables — including for saving best model.

```python
for epoch in range(1, EPOCHS+1):
    model.train()
    epoch_losses = []
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optim.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        epoch_losses.append(loss.item())
```
**Purpose:** Training loop per epoch:
1. `model.train()` — turn on dropout
2. `optim.zero_grad()` — reset gradients
3. `model(xb)` — forward pass (predictions)
4. `criterion(...)` — compute loss
5. `loss.backward()` — backward pass (compute gradients)
6. `clip_grad_norm_` — prevent exploding gradients
7. `optim.step()` — update model weights

```python
    val_loss, val_acc, val_f1, _, _ = evaluate(val_loader)
    ...
    if val_f1 > best_val_f1:
        best_val_f1 = val_f1
        best_state  = copy.deepcopy(model.state_dict())
        best_epoch  = epoch
        flag = '  ← new best'
    print(f'Epoch {epoch:2d} | ... | val_f1 {val_f1:.4f}{flag}')
```
**Purpose:** After each epoch:
- Evaluate on **validation set**
- If better than previous best → save copy of model weights
- This gives "best epoch" model (not necessarily the last epoch)

```python
model.load_state_dict(best_state)
```
**Purpose:** Restore the best model for final test evaluation.

### §6.5 — Final Evaluation on TEST set

```python
_, acc, f1, y_pred_nn, y_true_nn = evaluate(test_loader)
nn_results = {
    'accuracy':  accuracy_score(y_true_nn, y_pred_nn),
    'precision': precision_score(y_true_nn, y_pred_nn),
    'recall':    recall_score(y_true_nn, y_pred_nn),
    'f1':        f1_score(y_true_nn, y_pred_nn),
}
```
**Purpose:** Run best model on **untouched TEST set** at compute final metrics.

---

## §7 — Model Comparison

```python
compare = pd.DataFrame({
    'Logistic Regression (TF-IDF)':              lr_results,
    'PyTorch (Embedding + Pos.Enc. + Attention)': nn_results,
}).T.round(4)
print(compare.to_string())
```
**Purpose:** Side-by-side table ng metrics.

```python
ax = compare[['f1']].plot(kind='bar', figsize=(7,4), legend=False,
                          color=['#4C72B0','#DD8452'])
ax.set_title('Test-set F1 score comparison')
ax.set_ylim(0.9, 1.0)
for i, v in enumerate(compare['f1']):
    ax.text(i, v + 0.002, f'{v:.4f}', ha='center')
```
**Purpose:** Bar chart ng F1 scores. **Yan ang main figure ng study mo.** 📊

---

## §8 — Try It Yourself

```python
samples = [
    "You Won't Believe What This Dog Did Next",
    ...
]
lr_probs = logreg.predict_proba(tfidf.transform(samples))[:,1]
```
**Purpose:** Test sa pre-defined headlines:
- `predict_proba(...)[:,1]` — kunin ang probability of class 1 (clickbait)

```python
model.eval()
with torch.no_grad():
    enc = torch.tensor([encode(s) for s in samples], dtype=torch.long).to(device)
    nn_probs = torch.sigmoid(model(enc)).cpu().numpy()
```
**Purpose:** Same for the PyTorch model:
- Encode headlines into tensor
- Forward pass
- Sigmoid → probability between 0 and 1

```python
result = pd.DataFrame({
    'headline': samples,
    'LR P(clickbait)':       lr_probs.round(3),
    'Attention P(clickbait)': nn_probs.round(3),
})
```
**Purpose:** I-show results sa table.

---

## §8.1 — Interactive Predict

```python
def predict_headline(text):
    p_lr = float(logreg.predict_proba(tfidf.transform([text]))[0, 1])
    model.eval()
    with torch.no_grad():
        x = torch.tensor([encode(text)], dtype=torch.long).to(device)
        p_nn = float(torch.sigmoid(model(x)).cpu().item())
    label = lambda p: 'CLICKBAIT' if p > 0.5 else 'NOT clickbait'
    print(f'\nHeadline: {text!r}')
    print(f'  Logistic Regression : P(clickbait) = {p_lr:.3f}  →  {label(p_lr)}')
    print(f'  Self-Attention model: P(clickbait) = {p_nn:.3f}  →  {label(p_nn)}')

headline = input('Enter a headline: ')
predict_headline(headline)
```
**Purpose:**
- `predict_headline(text)` — function na nag-pre-predict gamit both models
- `input(...)` — Colab interactive prompt para makapag-type ka ng headline
- Threshold 0.5: above → CLICKBAIT, below → NOT clickbait

---

## Quick Glossary (mga terms na pwedeng hindi familiar)

| Term | Meaning sa Tagalog |
|---|---|
| **Tokenize** | Hatiin ang text into words/parts |
| **Vocabulary** | Listahan ng unique words sa training data |
| **Embedding** | Numerical vector representation ng word |
| **TF-IDF** | Score na nagsasabi kung gaano ka-importante ang word sa isang document |
| **Self-Attention** | Mechanism na nag-aaral kung anong words sa sentence ay related sa isa't isa |
| **Positional Encoding** | Way para malaman ng model ang **order** ng words |
| **Logit** | Raw score bago mag-sigmoid (any real number) |
| **Sigmoid** | Function na nag-convert ng logit to probability (0-1) |
| **Loss** | Measure of error (mas maliit, mas magaling) |
| **Gradient** | Direction kung saan dapat mag-update ang weights |
| **Backward pass** | Pag-compute ng gradients via backpropagation |
| **Epoch** | Isang full pass through the training data |
| **Batch** | Subset ng training data na pinro-process together |
| **Dropout** | Random "turning off" ng neurons during training (prevent overfitting) |
| **Overfitting** | Model na masyado nag-memorize ng training data, hindi marunong sa new data |
| **Regularization** | Techniques to prevent overfitting |
| **Hyperparameter** | Setting na pinipili mo bago mag-train (e.g., learning rate, C) |

---

## Para sa Report Mo

Mga key points na pwede mong i-discuss:

1. **Bakit balanced ang dataset?** → 50/50 class split, F1 ay valid metric
2. **Bakit 70/15/15 split?** → standard practice, may room for tuning at fair test
3. **Bakit TF-IDF + LR ang baseline?** → simple, fast, interpretable
4. **Bakit naka-add ng positional encoding?** → para makita ng self-attention ang word order
5. **Bakit best-epoch selection?** → iwas overfitting
6. **Bakit F1 instead of accuracy?** → mas rigorous, sensitive sa class imbalance (kahit balanced ngayon, good practice)
7. **Why might LR beat the NN?** → headlines are short and lexically distinctive (specific words/numbers strongly indicate clickbait), so bag-of-words representation is already very effective. Word order matters less here than in long text.
