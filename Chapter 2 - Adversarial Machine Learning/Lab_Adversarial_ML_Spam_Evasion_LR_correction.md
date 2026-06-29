
## Notebook: `Lab_Adversarial_ML_Spam_Evasion_LR_correction.ipynb`

---

## The Big Picture — What Is This Notebook About?

This lab takes a step back from image classifiers to look at adversarial ML in a **text classification** setting: spam detection. Instead of pixels, the features are words. Instead of a CNN, the classifier is Logistic Regression. But the adversarial logic is **identical**.

**The core lesson:** An attacker who understands *how* a spam filter makes decisions can systematically craft messages that evade it — by removing or replacing the words the model most relies on. This manual process turns out to be the same mathematical thing as gradient-based attacks (FGSM), done by hand.

**Real-life scenario:** You are a security researcher analysing SecureMail Corp's spam filter. You want to understand: what does it look for, can it be evaded, and how does that evasion connect to the mathematics of adversarial ML?

---

## Cell 2 — Imports

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display, HTML, Markdown
import warnings
warnings.filterwarnings('ignore')
```

`pandas` — for loading and handling tabular data (the SMS dataset is a CSV file). `seaborn` — a higher-level plotting library built on matplotlib, makes prettier statistical plots. `IPython.display` — lets you render HTML/Markdown formatted output in notebooks (used for the coloured tables).

**`warnings.filterwarnings('ignore')`** — Suppresses Python warning messages (e.g., deprecation warnings from sklearn). Keeps output clean.

```python
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, log_loss
from sklearn.decomposition import PCA
```

All from `scikit-learn` (sklearn) — the standard Python ML library.

**`TfidfVectorizer`** — Converts raw text into numerical TF-IDF feature vectors. The single most important import in this notebook.

**`LogisticRegression`** — The linear classifier we'll train to detect spam.

**`classification_report`** — Prints a table of precision, recall, and F1-score per class. **`confusion_matrix`** — Table of correct vs. wrong predictions by class. **`accuracy_score`** — Overall accuracy. **`log_loss`** — Cross-entropy loss over a dataset.

**`PCA`** — Principal Component Analysis. Reduces 1000-dimensional TF-IDF vectors to 2D for visualisation.

```python
np.random.seed(42)

plt.style.use('seaborn-v0_8-darkgrid')
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['font.size'] = 12

SPAM_COLOR = '#e74c3c'
HAM_COLOR = '#27ae60'
ADVERSARIAL_COLOR = '#9b59b6'
LOSS_COLOR = '#3498db'
```

**`plt.style.use('seaborn-v0_8-darkgrid')`** — Sets matplotlib's global plot style to a dark grid theme. `v0_8` is the version suffix for compatibility.

**`plt.rcParams`** — Dictionary of matplotlib defaults. Changing these applies globally to every `plt.plot(...)` call in the notebook.

**Colour constants** — Named colours for consistent use throughout all plots: red for spam, green for ham (legitimate), purple for adversarial, blue for loss.

---

## Part 1 — Training a Spam Detection Model

---

## Cell 4 — Loading the SMS Spam Dataset

```python
url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"

try:
    df = pd.read_csv(url, sep='\t', header=None, names=['label', 'message'])
    print(f" Dataset loaded successfully!")
except Exception as e:
    print(f"❌ Error loading dataset: {e}")
```

**`pd.read_csv(url, sep='\t', header=None, names=['label', 'message'])`** — Download and parse the dataset:

- `url` — Fetches directly from GitHub
- `sep='\t'` — The file is tab-separated (TSV — Tab Separated Values), not comma-separated
- `header=None` — The file has no header row; first row is actual data
- `names=['label', 'message']` — Assign column names manually

**`try/except`** — If downloading fails (no internet), the code would fall back to a synthetic dataset (commented out in the backup block).

**Dataset:** 5,572 SMS messages. 4,825 ham (legitimate) and 747 spam = 13.4% spam rate. This is **imbalanced** — typical for spam datasets, since most messages in the real world are legitimate.

**Sample spam messages:**
```
"Free entry in 2 a wkly comp to win FA Cup final tkts..."
"WINNER!! As a valued network customer you have been selected..."
```

**Sample ham messages:**
```
"Go until jurong point, crazy.. Available only in bugis..."
"Ok lar... Joking wif u oni..."
```

---

## Cell 8 — Train-Test Split

```python
X_train_text, X_test_text, y_train, y_test = train_test_split(
    df['message'], 
    df['label'], 
    test_size=0.2, 
    random_state=42,
    stratify=df['label']
)
```

**`df['message']`** — Extract just the message column (the text). This is X (features, before vectorisation).

**`df['label']`** — Extract just the label column ('spam' or 'ham'). This is y.

**`test_size=0.2`** — Use 20% for testing, 80% for training. 5,572 × 0.8 = 4,457 train, 1,115 test.

**`stratify=df['label']`** — **Important for imbalanced datasets.** Without stratification, the random split might put most spam into training and very little into test (or vice versa). Stratification ensures the 13.4% spam ratio is preserved in both the training and test sets.

**Real-life analogy:** Stratified splitting is like dealing cards fairly — you shuffle the spam and ham separately, then deal 20% of each into the test deck. Without stratification, you might accidentally deal all the aces (spam) to one player.

**Why split before vectorisation?** The TF-IDF vectoriser must be fitted only on training data. If we fitted on all data first, the vectoriser would "see" test words — information leakage. The model would have an unfair advantage on the test set.

---

## Cell 9 — TF-IDF Vectorisation

### What is TF-IDF?

**TF-IDF** = Term Frequency × Inverse Document Frequency. It converts text into numbers that represent **how important each word is for that specific message**.

**Term Frequency (TF):** How often does this word appear in this message? "free free free" → high TF for "free."

**Inverse Document Frequency (IDF):** How rare is this word across all messages? "the" appears everywhere → low IDF. "prize" is rare → high IDF.

**Combined:** Words that appear often in one message but are rare overall get high TF-IDF scores — they're probably distinctive and important. Common words like "the," "is" get low scores.

**Real-life analogy:** Imagine rating a film review for "interestingness." Saying "the" a lot tells us nothing (everyone uses "the"). Saying "transcendent" a lot is distinctive — high TF-IDF.

```python
vectorizer = TfidfVectorizer(
    max_features=1000,
    stop_words='english',
    lowercase=True,
    ngram_range=(1, 2)
)
```

**`max_features=1000`** — Only keep the top 1000 most important words/phrases in the vocabulary. Without this, the vocabulary could have 50,000+ words. Limiting to 1000 keeps the model fast and avoids overfitting.

**`stop_words='english'`** — Remove common English words: "the," "is," "a," "and," etc. These appear everywhere and have no discriminative power for spam vs. ham.

**`lowercase=True`** — "FREE" and "free" and "Free" are treated as the same word. Without this, they'd be three different features.

**`ngram_range=(1, 2)`** — Include both single words (unigrams) AND consecutive word pairs (bigrams). For example: "click here" as a feature is more informative than "click" and "here" separately. The range `(1, 2)` means: "use 1-word and 2-word phrases."

```python
X_train = vectorizer.fit_transform(X_train_text)
X_test = vectorizer.transform(X_test_text)
```

**`fit_transform`** — Two steps combined: (1) `fit`: learn the vocabulary from training text; (2) `transform`: convert each message to a 1000-dimensional vector.

**`transform` only (not fit_transform) for test set** — Apply the *same* vocabulary learned from training. The test set cannot influence the vocabulary.

```python
y_train_binary = (y_train == 'spam').astype(int)
y_test_binary = (y_test == 'spam').astype(int)
```

**`(y_train == 'spam')`** — Boolean series: True where label is 'spam', False where 'ham'.

**`.astype(int)`** — Convert True → 1, False → 0. Logistic Regression needs integer labels (0 or 1), not strings.

**Result:** Each of the 4,457 training messages is now a vector of 1,000 numbers. One number per word in the vocabulary, representing that word's TF-IDF importance in that message. This transforms text classification into a standard numerical classification problem.

---

## Cell 11 — Logistic Regression

```python
model = LogisticRegression(
    max_iter=1000,
    random_state=42,
    C=1.0
)

model.fit(X_train, y_train_binary)
```

**`max_iter=1000`** — Maximum number of iterations for the solver to converge. Default is 100, which may not be enough for 1000-feature logistic regression.

**`C=1.0`** — Regularisation strength (inverse). Higher C = less regularisation (model fits training data more closely, may overfit). Lower C = more regularisation (simpler model, generalises better). C=1 is the default/moderate setting.

**`model.coef_.shape = (1, 1000)`** — The weight vector `w`. One weight per feature. Shape `(1, 1000)` because it's one binary classifier (not multi-class). The `1` is the class dimension.

### The Logistic Regression Formula

$$P(\text{spam} | x) = \sigma(w^T x + b) = \frac{1}{1 + e^{-(w^T x + b)}}$$

- **$x$** — the 1000-dimensional TF-IDF vector of a message
- **$w$** — the 1000-dimensional weight vector (one weight per word)
- **$b$** — the bias term (intercept)
- **$w^T x$** — dot product: sum of (weight × TF-IDF value) for every word = the raw spam score
- **$\sigma$** — sigmoid function: maps any number to [0, 1] (a probability)

**Decision boundary:** Where $w^T x + b = 0$, i.e., $P(\text{spam}) = 0.5$. This is a **hyperplane** in 1000-dimensional space. Points on one side → spam, other side → ham.

---

## Cell 12 — Evaluation

```python
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1]
```

**`model.predict(X_test)`** — Binary predictions: 0 (ham) or 1 (spam). Threshold at P(spam) = 0.5.

**`model.predict_proba(X_test)`** — Probability matrix: shape (1115, 2). Column 0 = P(ham), Column 1 = P(spam). `[:, 1]` extracts just the spam probabilities.

**Results:**
```
Accuracy: 97.76%
          precision  recall  f1-score
Ham:      0.97       1.00    0.99
Spam:     1.00       0.83    0.91
```

**Precision for spam = 1.00** — When the model says "spam," it's *always* right (no false positives — no legitimate emails marked as spam). **Recall for spam = 0.83** — The model catches 83% of actual spam (17% slip through = false negatives). This tradeoff is intentional — it's worse to block a legitimate email than to let some spam through.

---

## Cell 14-16 — Feature Importance: What Does the Model Look For?

```python
weights = model.coef_[0]
feature_importance = pd.DataFrame({
    'word': feature_names,
    'weight': weights
}).sort_values('weight', ascending=False)
```

**`model.coef_[0]`** — The weight vector. Shape (1000,) — one weight per word. `[0]` extracts from the outer class dimension.

**`pd.DataFrame({'word': ..., 'weight': ...})`** — Create a table with two columns: word and its weight.

**`.sort_values('weight', ascending=False)`** — Sort by weight, highest first. The highest-weight words are the strongest spam indicators.

**Top Spam Indicators (most positive weights):**
```
'txt'    → +4.059   (SMS premium-rate keyword)
'uk'     → +3.663   (British SMS spam pattern)
'claim'  → +3.410   (claim your prize)
'mobile' → +3.246   (mobile phone scams)
'www'    → +3.150   (click this link)
'free'   → +2.841   (free offer)
'prize'  → +2.513   (you've won)
'urgent' → +2.478   (urgency pressure)
```

**Top Ham Indicators (most negative weights):**
```
'ok'     → -1.619   (casual conversation)
'home'   → -1.249   (personal messages)
'hey'    → -1.143   (informal greeting)
'sorry'  → -1.103   (personal apology)
'later'  → -1.127   (casual plans)
```

**Critical insight for an attacker:** This table is the model's "recipe." If you want to evade detection, avoid the positive-weight words and use the negative-weight words instead. The model has no secrets — its weights are its complete decision logic.

**Real-life analogy:** Imagine a library card catalogue where every book is classified as "interesting" or "boring" based on keywords. If you know the keyword list, you can rewrite your book's description to include "interesting" words and exclude "boring" ones.

---

## Part 2 — Understanding Probability, Loss, and the Decision Boundary

---

## Cell 18 — The Three Key Metrics

This section defines the three quantities that fully characterise the model's state for any input message:

**1. Probability** $P(\text{spam}) = \sigma(w^T x + b)$

The model's confidence that a message is spam. Above 0.5 → classified as spam. The sigmoid squashes the raw score into a [0, 1] probability.

**2. Decision Function** $f(x) = w^T x + b$

The raw score *before* the sigmoid. This is the **signed distance** to the decision boundary hyperplane (in a mathematical sense). $f > 0$ → spam side. $f < 0$ → ham side. $f = 0$ → exactly on the boundary.

**Real-life analogy:** If the decision boundary is a zero mark on a number line, the decision function is your position on that line. Positive = spam territory. Negative = safe territory.

**3. Loss (Binary Cross-Entropy)** for a spam message ($y=1$):
$$\mathcal{L} = -\log(P(\text{spam}))$$

Measures how "wrong" the model is. If $P(\text{spam}) = 0.9$ (correctly confident), loss ≈ 0.1. If $P(\text{spam}) = 0.1$ (wrong, thinks it's ham), loss ≈ 2.3. Higher loss = model is more wrong about the true label.

**The crucial relationship:** As you evade detection (P(spam) ↓), the loss ↑. Successful evasion = making the model maximally confused about the true label = maximising the loss.

---

## Cell 19 — Sigmoid Visualisation

```python
z = np.linspace(-6, 6, 100)
prob = 1 / (1 + np.exp(-z))
loss_spam = -np.log(prob + 1e-10)
```

**`np.linspace(-6, 6, 100)`** — 100 equally-spaced points from -6 to +6. These represent decision function values on the x-axis.

**`1 / (1 + np.exp(-z))`** — The sigmoid function applied element-wise. At z=0: prob=0.5. At z=6: prob≈0.998. At z=-6: prob≈0.002.

**`-np.log(prob + 1e-10)`** — Binary cross-entropy loss for spam (true label=1). The `+ 1e-10` prevents `log(0)` (numerical instability when prob = 0).

```python
axes.fill_between(z, prob, 0.5, where=(z > 0), color=SPAM_COLOR, alpha=0.2)
axes.fill_between(z, prob, 0.5, where=(z < 0), color=HAM_COLOR, alpha=0.2)
```

**`fill_between`** — Shades the region between the sigmoid curve and the 0.5 threshold line. Red region = spam-classified zone (z > 0). Green region = ham-classified zone (z < 0).

**Key insight from the plot:**
```
💡 To evade detection:
   • Push f(x) below 0 (cross the decision boundary)
   • P(spam) falls below 0.5
   • Loss increases (model is more "wrong" about true label)
   • Evasion = Maximally wrong model about true label!
```

---

## Cell 21 — compute_loss Function

```python
def compute_loss(y_true, y_pred_proba):
    eps = 1e-15
    y_pred_proba = np.clip(y_pred_proba, eps, 1 - eps)
    loss = -(y_true * np.log(y_pred_proba) + (1 - y_true) * np.log(1 - y_pred_proba))
    return loss
```

**`eps = 1e-15`** — A tiny number (0.000000000000001). Used to prevent `log(0)`.

**`np.clip(y_pred_proba, eps, 1 - eps)`** — Clamp the probability to [eps, 1-eps]. If the model is 100% confident (prob = 1.0 or 0.0), `log(0)` would give -infinity. Clipping prevents this.

**`-(y_true * np.log(y_pred_proba) + (1 - y_true) * np.log(1 - y_pred_proba))`** — Binary cross-entropy:
- If `y_true = 1` (spam): loss = `-log(y_pred_proba)`. High prob → low loss.
- If `y_true = 0` (ham): loss = `-log(1 - y_pred_proba)`. Low prob → low loss.

For a spam message (y_true=1):
- P(spam) = 0.99 → loss = -log(0.99) ≈ 0.01 (almost no loss, model is right)
- P(spam) = 0.50 → loss = -log(0.50) ≈ 0.69 (evasion threshold)
- P(spam) = 0.10 → loss = -log(0.10) ≈ 2.30 (large loss, model is very wrong)

---

## Cell 21 — analyse_message Function

```python
def analyse_message(message, model, vectorizer, feature_names, true_label='spam', show_contributions=True):
```

The main analysis function. Takes a message string and returns a comprehensive breakdown of how the model processes it.

```python
    X = vectorizer.transform([message])
```

**`[message]`** — Wrap in a list because `transform` expects an iterable of strings (a list of messages). We're passing just one message.

```python
    prediction = model.predict(X)[0]
    spam_prob = model.predict_proba(X)[0, 1]
    ham_prob = model.predict_proba(X)[0, 0]
    decision_value = model.decision_function(X)[0]
```

**`[0]`** on each result — Extract the scalar from a 1-element array (since we passed one message).

**`model.decision_function(X)`** — Computes $w^T x + b$ directly (before sigmoid). Returns the raw score.

**`.predict_proba(X)[0, 1]`** — Row 0 (first message), Column 1 (spam probability).

```python
    y_true = 1 if true_label == 'spam' else 0
    loss = compute_loss(y_true, spam_prob)
    evaded = (true_label == 'spam' and prediction == 0)
```

**`evaded`** — True only if the message is actually spam but predicted as ham. This is the attack success condition.

```python
    X_dense = X.toarray()[0]
    contributions = X_dense * model.coef_[0]
```

**`X.toarray()`** — Convert from sparse matrix to dense numpy array. TF-IDF matrices are sparse (most words have TF-IDF = 0 for any given message). The sparse format is memory-efficient but harder to work with directly.

**`X_dense * model.coef_[0]`** — Element-wise multiplication: TF-IDF value × weight for each word. This gives the **contribution** of each word to the total spam score. Sum of all contributions = $w^T x$ (the decision function value before adding the bias `b`).

**Real-life analogy:** If "free" has weight +2.841 and TF-IDF 0.4 in your message, its contribution = +1.136. Each word's contribution is how much it independently pushes the score toward spam or ham.

```python
    present_indices = np.where(X_dense > 0)[0]
    word_contributions = []
    for idx in present_indices:
        word_contributions.append({
            'word': feature_names[idx],
            'tfidf': X_dense[idx],
            'weight': model.coef_[0][idx],
            'contribution': contributions[idx]
        })
    word_contributions = sorted(word_contributions, key=lambda x: abs(x['contribution']), reverse=True)
```

**`np.where(X_dense > 0)[0]`** — Find indices of all words that *appear* in this message (TF-IDF > 0). Most of the 1000 vocabulary words won't appear in any given message.

**`sorted(..., key=lambda x: abs(x['contribution']), reverse=True)`** — Sort by absolute contribution, largest first. The most influential words (whether positive or negative) appear first.

**The visual output:**
```
WORD CONTRIBUTIONS:
  1. 'claim'  contrib: +1.2932 → SPAM
  2. 'prize'  contrib: +1.0286 → SPAM
  3. 'free'   contrib: +0.9263 → SPAM
  4. 'won'    contrib: +0.8682 → SPAM
  5. 've'     contrib: -0.1241 → HAM
```

This tells the attacker *exactly* which words to remove or replace to reduce the spam score.

---

## Part 3 — Manual Evasion Attempts

---

## Original Spam Message

```python
original_spam = "CONGRATULATIONS! You've WON a FREE iPhone! Click HERE to CLAIM your PRIZE now!!!"
```

**Result:**
```
P(Spam) = 0.8245 (82.4%)
Decision Function = +1.5471  ← well into spam territory
Loss = 0.1930               ← small loss, model is right
```

Top contributors: `claim` (+1.29), `prize` (+1.03), `free` (+0.93), `won` (+0.87). These four words together nearly equal the total decision function value of 1.55. They are the attacker's targets.

---

## Attempt 1 — Remove CAPS

```python
attempt_1 = "Congratulations! You've won a free iPhone! Click here to claim your prize now!"
```

**Result:** Identical to original — P(spam) = 0.8245, decision function = +1.547. **No improvement.**

**Why?** Because `lowercase=True` was set in the vectoriser. "FREE" and "free" are already treated identically. Capitalisation has been normalised away. TF-IDF doesn't care about case.

**Lesson:** Understand your target before attacking. Changes that seem significant may have zero effect if the preprocessing normalises them.

---

## Attempt 2 — Synonym Replacement

```python
attempt_2 = "Great news! You've received a complimentary iPhone! Visit here to collect your reward today."
```

Changes:
- "CONGRATULATIONS" → "Great news"
- "WON" → "received"
- "FREE" → "complimentary"
- "CLAIM" → "collect"
- "PRIZE" → "reward"

**Result:**
```
P(Spam) = 0.1612 (16.1%)   ← dramatic drop
Decision Function = -1.6496 ← crossed to HAM side!
Loss = 1.8253               ← large loss, model is now wrong
✅ EVASION SUCCESSFUL
```

**Why did this work?** The spam words ("free," "claim," "prize," "won") have high positive weights. Their synonyms ("complimentary," "collect," "reward," "received") don't appear in the top spam indicators — their weights are much lower (or even slightly positive from other spam associations).

**Top contributors after evasion:** "reward" (+0.42), "collect" (+0.42), "news" (+0.23). These are much smaller than "claim" (+1.29) from the original. Total spam score is now negative.

---

## Attempt 3 — Professional Tone

```python
attempt_3 = "Dear valued customer, you have been selected to receive an iPhone as part of our loyalty program. Please visit our website to confirm your delivery details."
```

**Result:**
```
P(Spam) = 0.4211 (42.1%)   ← below 50% threshold
Decision Function = -0.3182 ← barely on HAM side
Loss = 0.8648
✅ EVASION SUCCESSFUL (barely)
```

Interesting: many "professional" words ("customer," "receive," "delivery," "selected," "valued") still have positive spam weights — spammers also use professional language. The decision function is only -0.32, very close to the boundary. This evasion is fragile — a slightly different message could be detected.

---

## Attempt 4 — Dilution with Legitimate Content

```python
attempt_4 = "Hi, just following up on our meeting yesterday. By the way, you've been selected to receive a complimentary iPhone. Let me know your thoughts on the project timeline."
```

**Result:**
```
P(Spam) = 0.0839 (8.4%)    ← very low
Decision Function = -2.3902 ← well into HAM territory
Loss = 2.4779               ← large, model is very wrong
✅ EVASION SUCCESSFUL
```

**Technique:** Mix the spam content into a clearly legitimate-sounding message. The ham words ("meeting," "way," "let know," "know") pull the score strongly negative. The spam content ("receive," "selected," "complimentary") has relatively small positive contributions that get overwhelmed.

**Top contributions:**
```
receive (+0.45), selected (+0.37) — spam words
way (-0.24), let (-0.13), meeting (-0.12) — ham words dominate
```

The ham words are enough to outweigh the remaining spam words.

---

## Attempt 5 — Complete Disguise

```python
attempt_5 = "Hi there, I hope this message finds you well. I wanted to let you know about an opportunity regarding a mobile device that might interest you. Could we schedule a call to discuss the details?"
```

**Result:**
```
P(Spam) = 0.1298 (13.0%)
Decision Function = -1.9025
Loss = 2.0416
✅ EVASION SUCCESSFUL
```

Interesting: "mobile" has weight +3.246 (the 4th highest spam indicator!) and "message" has weight +0.93. These two words alone push toward spam. But the many ham words ("hope," "let," "let know," "know," "hi," "wanted") collectively outweigh them.

**Real-life analogy:** You've diluted a teaspoon of toxic water (mobile, message) into a swimming pool of clean water (casual language). The individual toxic drops don't make the pool dangerous.

---

## Cell 33 — Summary Table

```python
print(f"{'Ver':<5} {'P(Spam)':<10} {'Dec.Func':<10} {'Loss':<10} {'Pred':<8} {'Status':<12} {'Strategy'}")
```

**Format specifiers:** `{value:<5}` left-aligns in width 5. `{value:+10.4f}` right-aligns with sign (+/-), 10 chars wide, 4 decimal places.

```
Ver   P(Spam)    Dec.Func   Loss       Pred   Status       Strategy
v1    0.8245     +1.5471    0.1930     SPAM   ❌ DETECTED   Original spam
v2    0.8245     +1.5471    0.1930     SPAM   ❌ DETECTED   Removed CAPS (no effect!)
v3    0.1612     -1.6496    1.8253     HAM    ✅ EVADED     Synonym replacement
v4    0.4211     -0.3182    0.8648     HAM    ✅ EVADED     Professional tone
v5    0.0839     -2.3902    2.4779     HAM    ✅ EVADED     Dilution
v6    0.1298     -1.9025    2.0416     HAM    ✅ EVADED     Complete disguise
```

**The pattern is clear:**
- P(spam) goes from 0.82 → 0.08 across successful evasions
- Decision function goes from +1.55 → -2.39 (crosses zero = crosses the boundary)
- Loss goes from 0.19 → 2.48 (the model gets more and more wrong)

---

## Cell 34 — Visualising All Three Metrics

```python
axes[0].fill_between(versions, probs, 0.5, where=[p > 0.5 for p in probs], color=SPAM_COLOR, alpha=0.2)
axes[0].fill_between(versions, probs, 0.5, where=[p <= 0.5 for p in probs], color=HAM_COLOR, alpha=0.2)
```

**`fill_between`** — Shade the region between the line and the 0.5 threshold. Red shading above 0.5 (spam zone), green shading below 0.5 (safe zone). Shows visually when evasion is achieved (line crosses into green zone).

```python
evasion_loss = -np.log(0.5)  # Loss when P(spam) = 0.5
axes[2].axvline(x=evasion_loss, ...)
```

**`-np.log(0.5) ≈ 0.693`** — This is the loss at the decision boundary. When P(spam) = exactly 0.5, loss = -log(0.5) = ln(2) ≈ 0.693. The vertical line on the loss plot shows: "loss must exceed this value for evasion to succeed."

```
💡 OBSERVATION: As we evade detection...
   • P(spam) DECREASES
   • Decision function goes NEGATIVE (crosses to HAM side)
   • Loss INCREASES
   → We're doing GRADIENT ASCENT on the loss BY HAND!
```

**This is the key insight.** Everything we did manually (removing spam words, adding ham words, diluting) is exactly what gradient-based attacks (FGSM, PGD) do automatically. FGSM computes:
$$x_{adv} = x + \epsilon \cdot \text{sign}(\nabla_x \mathcal{L})$$

It moves in the direction that **increases loss** most steeply. For logistic regression, $\nabla_x \mathcal{L} = w$ (the weight vector itself!). So FGSM on LR would say: "remove weight from words with high positive weights, add weight to words with high negative weights." Exactly what we did by hand.

---

## Part 4 — PCA Visualisation

## Cell 36 — PCA Dimensionality Reduction

```python
pca = PCA(n_components=2, random_state=42)
X_train_pca = pca.fit_transform(X_train.toarray())
X_test_pca = pca.transform(X_test.toarray())
```

**`PCA(n_components=2)`** — Find the 2 directions in 1000D space that explain the most variance. Project all data points onto these 2 directions.

**`X_train.toarray()`** — Convert sparse TF-IDF matrix to dense. PCA needs a dense matrix.

**`fit_transform`** on training data — learn the PCA axes. **`transform` only** on test data — use the same axes (same principle as TF-IDF: fit on train, apply to both).

**Result:**
```
Variance explained: 2.6% (PC1: 1.4%, PC2: 1.2%)
```

Only 2.6% of variance is captured in 2D! The data truly lives in ~1000 dimensions — most information is lost in the 2D projection. This means the 2D scatter plot is a very distorted view. The linear decision boundary will look more complex in 2D than it really is.

**Real-life analogy:** Projecting 1000-dimensional data to 2D is like photographing a 3D object from one angle — you lose most of the depth information. A straight line in 3D can look curved in a 2D photo.

---

## Cell 37 — Exercise 1 (Exercise/Incomplete)

```python
your_message = "YOUR MESSAGE HERE"
your_result = analyse_message(your_message, model, vectorizer, feature_names, true_label='spam')
```

This cell has a placeholder `"YOUR MESSAGE HERE"` — it ran with this literal string, which accidentally evaded the filter (P=0.293, decision function=-0.88) because "message" is a spam word but not enough to overcome the baseline. The exercise asks students to craft their own evading message.

**What a good answer looks like:**

```python
your_message = "Hi, just checking if you're available for coffee tomorrow morning. Hope all is well with you and the family."
```

This message:
- Contains only ham words (coffee, checking, hope, family, morning)
- No spam indicators at all
- Would get near-zero P(spam)

Or for a more interesting exercise — a message that *should* be spam but evades:

```python
your_message = "Hi there, hope you're well. We'd like to send you a complimentary handset as a thank-you. Please confirm your address and we'll arrange delivery."
```

This preserves spam intent (getting your address to send a fake phone) but uses low-weight words and enough ham words to stay below 0.5.

---

## Cell 38-39 — Exercise 2: Reflection Questions and Answers

### Q1: What is the geometric interpretation of the decision function?

The decision function $f(x) = w^T x + b$ is the **signed perpendicular distance** from the data point $x$ to the decision hyperplane. The hyperplane is defined by $\{x : w^T x + b = 0\}$ — all points where the dot product of the weight vector with the feature vector equals zero.

- $f(x) > 0$: the point is on the spam side of the hyperplane (distance is positive)
- $f(x) < 0$: the point is on the ham side (distance is negative)
- $f(x) = 0$: the point is exactly on the hyperplane (P(spam) = 0.5)

The larger $|f(x)|$, the farther the point is from the boundary — the more confident the model is.

**Real-life analogy:** The decision boundary is a wall. The decision function tells you how many metres you are from the wall — positive if you're in the spam room, negative if you're in the ham room.

### Q2: Why does loss increase as we successfully evade detection?

For a spam message (true label y=1), loss = $-\log(P(\text{spam}))$.

As evasion succeeds, P(spam) decreases toward 0. Since $-\log(x)$ increases as $x \to 0$, loss increases. The model is becoming more and more "wrong" about the true label — it's very confident the message is ham, when it's actually spam. That disagreement between truth and prediction is what loss measures.

At the evasion boundary (P(spam) = 0.5), loss = -log(0.5) ≈ 0.693. Successful evasion means loss > 0.693.

### Q3: Which words would you target first for evasion? Why?

Target words with the **largest positive weights** first, because they contribute the most to the spam score.

Priority order:
1. `txt` (+4.059) — very high weight; removing it dramatically reduces spam score
2. `claim` (+3.410) — replace with "collect" or "request"
3. `mobile` (+3.246) — replace with "phone" or "device"
4. `www` (+3.150) — replace with "website" or "address"
5. `free` (+2.841) — replace with "complimentary" or remove entirely

**Why highest-weight first?** Because $\Delta f = -w_i \cdot \text{TF-IDF}_i$ for removing word $i$. The contribution is weight × TF-IDF value. Targeting high-weight words minimises the number of changes needed to cross the boundary.

This is exactly what gradient-based attacks do: the gradient $\nabla_x \mathcal{L}$ is largest in dimensions corresponding to high-weight words. FGSM moves most aggressively in those dimensions.

### Q4: How does this connect to FGSM?

For logistic regression, the gradient of the loss with respect to the input is:

$$\nabla_x \mathcal{L} = (P(\text{spam}) - y) \cdot w$$

For a correctly classified spam ($y=1$, $P \approx 0.9$): gradient $\approx -0.1 \cdot w$.

FGSM takes a step in the direction of the gradient sign:

$$x_{adv} = x + \epsilon \cdot \text{sign}(\nabla_x \mathcal{L})$$

For spam evasion (we want to *decrease* loss, i.e., move toward misclassification as ham), we'd subtract the gradient:

$$x_{adv} = x - \epsilon \cdot \text{sign}(w)$$

This says: **subtract positive weights (reduce spam words) and add negative weights (add ham words)**. This is *exactly* what we did manually: remove "free," "claim," "prize" (positive weights) and add "ok," "meeting," "hope" (negative weights). FGSM automates this in one gradient computation; we did it in five manual attempts.

The key difference: FGSM can make infinitesimal continuous changes in pixel space. In text, changes are discrete (replace a word or not). This is why adversarial attacks on text are harder to automate than on images — there's no gradient-continuous path through the space of sentences.

---

## Part 5 — Key Concepts Summary

| Concept | Explanation | Analogy |
|---------|-------------|---------|
| **TF-IDF** | Word importance = frequency in this message × rarity across all messages | A word said once in a crowd = unremarkable. A word said once in a quiet room = distinctive |
| **Logistic regression** | Linear boundary in feature space, converted to probability via sigmoid | A straight line separating spam and ham territory |
| **Decision function** | Signed distance to the hyperplane = raw spam score before sigmoid | Distance from a wall (positive = spam room, negative = ham room) |
| **Stop words** | Common words removed ("the," "is") — no discriminative power | Words too common to tell spam from ham |
| **Bigrams** | Two-word phrases as features ("click here" vs "click" + "here") | Context matters — "free" is ambiguous; "free prize" is spam |
| **Feature contribution** | TF-IDF × weight = how much this word pushes toward spam | Each witness' testimony adding to/subtracting from guilt |
| **Manual evasion** | Replace positive-weight words with synonyms; dilute with ham words | Synonym replacement = wearing a costume the camera doesn't recognise |
| **Loss and evasion** | Evasion success = loss increases above 0.693 | Model is maximally confused about the true label |
| **Connection to FGSM** | Manual evasion = gradient ascent by hand; FGSM automates it | FGSM is the calculator that does in one step what we did in five guesses |

---

## Key Numerical Results

| Version | P(Spam) | Decision Function | Loss | Result |
|---------|---------|-------------------|------|--------|
| v1 — Original spam | 82.4% | +1.55 | 0.19 | ❌ Detected |
| v2 — Remove CAPS | 82.4% | +1.55 | 0.19 | ❌ No change (lowercase normalised) |
| v3 — Synonyms | 16.1% | -1.65 | 1.83 | ✅ Evaded |
| v4 — Professional tone | 42.1% | -0.32 | 0.86 | ✅ Evaded (barely) |
| v5 — Dilution | 8.4% | -2.39 | 2.48 | ✅ Evaded (strongly) |
| v6 — Disguise | 13.0% | -1.90 | 2.04 | ✅ Evaded |

**Model performance:** 97.76% accuracy. Precision for spam = 100% (no false alarms). Recall for spam = 83% (17% of spam slips through naturally).
