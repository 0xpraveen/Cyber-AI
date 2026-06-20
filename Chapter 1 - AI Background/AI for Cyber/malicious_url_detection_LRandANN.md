# 📄 File 3: `malicious_url_detection_LRandANN.ipynb` — Line-by-Line Explanation 
## What is this whole program doing?

Every time you click a link — in an email, on social media, or in a text message — there's a chance it could be a **malicious URL**: a fake website designed to steal your password, install malware, or trick you into giving away personal information. This is called **phishing**.

This program builds two AI models that look at a URL's structure (not even visiting it) and decide: **is this link safe or dangerous?**

**Real-life analogy:** Imagine a security expert who can look at the address written on an envelope and tell you — before you even open it — whether it's a scam letter. They're not reading the contents, just analysing the address itself: Is it suspiciously long? Does it have weird characters? Does it pretend to be from a bank?

The two AI models built here are:
1. **Logistic Regression** — a simple, fast model (like a checklist)
2. **ANN (Artificial Neural Network)** — a more powerful, multi-layer model

---

## 🔷 CELL 1 (Markdown) — Title & Description

This is just a text cell explaining the notebook's purpose. It mentions:
- **Dataset source:** PhishTank / OpenPhish — real-world databases of known phishing URLs collected from the internet
- **ELE8100** — the module code for the Cyber AI course

---

## 🔷 CELL 2 — Install Packages

```python
!pip install -q torch torchvision torchaudio
!pip install -q pandas scikit-learn matplotlib tldextract kaggle
```
**What it does:** Installs the required Python libraries if they're not already installed.
- `!` at the start means this is a **shell command** (runs in the terminal, not Python)
- `-q` means "quiet" — suppresses all the installation output text
- `tldextract` — a special library for parsing URLs (extracting domain, subdomain, etc.) — new compared to previous files
- `kaggle` — tool to download datasets from Kaggle (a popular data science website)

**Real-life analogy:** Like installing apps on your phone before using them.

---

## 🔷 CELL 3 (Markdown) — Dataset Description

Explains that the dataset comes from **Kaggle** (a dataset sharing platform) and contains URLs labelled as either `"bad"` (phishing/malicious) or `"good"` (safe). It has over 500,000 URLs.

---

## 🔷 CELL 4 — Upload Dataset (Colab only)

```python
from google.colab import files
files.upload()
```
**What it does:** If running on Google Colab (an online coding environment), this pops up a file browser so you can upload the dataset CSV file from your computer.

**Note:** If running locally (on your own PC), you skip this and just have the file already in the folder.

---

## 🔷 CELL 5 — Load the Dataset

```python
import pandas as pd

df = pd.read_csv("phishing_site_urls.csv")
df.head()
```
**What it does:**
- `pd.read_csv(...)` — reads the CSV file into a pandas DataFrame (a table)
- `df.head()` — shows the first 5 rows of the table

**The output looks like:**
```
URL                                                    Label
nobell.it/70ffb52d079109dca5664cce6f317373782/...     bad
www.dghjdgf.com/paypal.co.uk/cycgi-bin/webscrc...     bad
```

Notice the URLs are labelled `"bad"`. Some are clearly suspicious — for example, `www.dghjdgf.com/paypal.co.uk/...` is pretending to be PayPal's website but the actual domain is `dghjdgf.com`, not `paypal.co.uk`.

---

## 🔷 CELL 6 — Import All Libraries

```python
import pandas as pd
import numpy as np
import re
```
- `pandas` — for handling the table of URLs
- `numpy` — for fast number operations
- `re` — the **Regular Expressions** library. Lets you find patterns in text (e.g., "count all characters that aren't letters or numbers")

**Real-life analogy:** `re` is like a very powerful search tool — instead of searching for one exact word, you can search for patterns like "any sequence of 3 digits" or "any character that's not a letter."

```python
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
```
PyTorch and its components — same as before. The AI building toolkit.

```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
```
Scikit-learn tools — for splitting data, scaling features, and measuring performance. Same as File 2.

```python
import tldextract
```
**New library!** `tldextract` is a specialist tool for breaking a URL into its parts:
- **Subdomain** — e.g., `www` or `mail`
- **Domain** — e.g., `google` or `paypal`
- **Suffix/TLD** — e.g., `.com`, `.co.uk`, `.net`

**Example:** For `mail.google.com`:
- subdomain = `mail`
- domain = `google`
- suffix = `com`

**Why is this useful for detecting phishing?** A real PayPal URL is `paypal.com` — the domain is `paypal`. A fake one might be `paypal.com.evil-site.ru` — here the domain is actually `evil-site` and `paypal.com` is just the subdomain. `tldextract` lets us spot this.

```python
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
```
For plotting graphs and confusion matrices — same as before.

---

## 🔷 CELL 7 — Feature Engineering (The Most Important Step!)

This is the **heart** of the whole program. Instead of feeding raw URLs (text strings) directly into the AI, we extract **numerical features** — measurable properties of the URL that help distinguish malicious ones from safe ones.

```python
def extract_features(url):
    features = {}
```
Defines a function that takes one URL (a text string) and returns a dictionary of numerical features.

---

```python
    features['url_length'] = len(url)
```
**What it does:** Counts the total number of characters in the URL.  
**Why:** Malicious URLs tend to be much longer than normal ones. Phishing sites often add lots of fake path segments to look convincing, e.g., `/paypal.com/login/verify/secure/account/update/...`  
**Real-life analogy:** A suspicious letter with an unusually long return address is a red flag.

---

```python
    features['num_digits'] = sum(c.isdigit() for c in url)
```
**What it does:** Counts how many digits (0–9) are in the URL.  
**Why:** Legitimate websites rarely have many numbers in their URLs. But auto-generated phishing domains often do, e.g., `a4k93m.malware-site.com`.  
`c.isdigit()` returns `True` if character `c` is a digit — `sum()` counts all the `True` values.

---

```python
    features['num_special_chars'] = len(re.findall(r'[^a-zA-Z0-9]', url))
```
**What it does:** Counts characters that are NOT letters or numbers (e.g., `-`, `_`, `@`, `%`, `=`, `?`, etc.).  
`re.findall(r'[^a-zA-Z0-9]', url)` — the `^` inside `[]` means "NOT these characters." So this finds everything that isn't a letter or digit.  
**Why:** Legitimate URLs have a predictable structure. Phishing URLs often have many unusual characters to confuse people or bypass filters.

---

```python
    features['num_dots'] = url.count('.')
```
**What it does:** Counts the number of `.` characters in the URL.  
**Why:** Normal URLs have 1–3 dots (e.g., `www.google.com` = 2 dots). Many dots suggest subdomain abuse, like `paypal.com.login.verify.evil.ru` (5 dots!).

---

```python
    features['num_slashes'] = url.count('/')
```
**What it does:** Counts `/` characters.  
**Why:** More slashes = deeper directory path. Phishing sites often create very deep fake paths to look legitimate.

---

```python
    features['num_at'] = url.count('@')
```
**What it does:** Counts `@` symbols in the URL.  
**Why:** The `@` symbol in a URL is a classic phishing trick. In `http://paypal.com@evil.com`, the browser actually goes to `evil.com` — but to a human glancing at it, it looks like PayPal. Any `@` in a URL is a major red flag.

---

```python
    features['has_https'] = int(url.startswith("https"))
```
**What it does:** Checks if the URL starts with `https` (secure) — returns 1 if yes, 0 if no.  
**Why:** Real websites use `https`. However, note that many modern phishing sites also use `https` now (they can get free SSL certificates), so this feature alone isn't enough — but it's still a useful signal.

---

```python
    ext = tldextract.extract(url)
    features['subdomain_length'] = len(ext.subdomain)
    features['domain_length'] = len(ext.domain)
```
**What it does:** Uses `tldextract` to break the URL into parts and measure the length of the subdomain and domain.  
**Why:**
- A very long domain name is suspicious (e.g., `paypalloginverification.com` vs `paypal.com`)
- A long subdomain is suspicious (e.g., `paypal.com.secure.login.evil.ru`)

---

```python
    return features
```
Returns the dictionary of all 9 features for this URL.

---

```python
X = df['URL'].apply(extract_features).apply(pd.Series)
```
**What it does:** Applies `extract_features` to **every URL** in the dataset, creating a table where each row is a URL and each column is one feature.
- `.apply(extract_features)` — runs the function on each URL
- `.apply(pd.Series)` — converts the dictionary output into proper columns

**Result:** A table with ~550,000 rows and 9 columns (url_length, num_digits, etc.)

---

```python
y = (df['Label'] == 'bad').astype(int)
```
**What it does:** Creates the labels. Wherever `Label == 'bad'`, this gives `True` (converted to `1`). Where it's `'good'`, it gives `False` (converted to `0`).
- `1` = malicious URL
- `0` = safe URL

---

## 🔷 CELL 8 — Train/Test Split and Normalisation

```python
X_train, X_test, y_train, y_test = train_test_split(
    X.values, y.values, test_size=0.2, stratify=y, random_state=42
)
```
**What it does:** Splits data into 80% training and 20% testing — same concept as File 2.
- `.values` — extracts raw NumPy arrays from the DataFrame
- `stratify=y` — ensures both splits have the same ratio of malicious:safe URLs

---

```python
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
```
**What it does:** Normalises all 9 features.  
**Important difference from File 2:** Here we scale ALL features (not just 2), because all 9 were engineered from scratch and none are pre-scaled.

Also notice:
- `fit_transform` on training data — calculates mean/std FROM training data, then scales it
- `transform` (not `fit_transform`) on test data — uses the SAME mean/std from training data to scale the test data

**Why not fit on test data?** The test set must simulate "unseen future data." If you calculate scaling from it, you're cheating — the model has indirectly peeked at test data statistics.

---

## 🔷 CELL 9 — PyTorch Dataset

```python
class URLDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
```
**What it does:** Creates a custom PyTorch Dataset. Converts NumPy arrays directly to tensors in `__init__` (slightly different from File 1 which did it in `__getitem__`, but both approaches work fine).

```python
    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
```
Standard Dataset methods — tells PyTorch the size and how to fetch one item by index.

```python
train_loader = DataLoader(URLDataset(X_train, y_train), batch_size=64, shuffle=True)
test_loader  = DataLoader(URLDataset(X_test, y_test),   batch_size=64)
```
Creates DataLoaders serving batches of 64 URLs at a time.

---

## 🔷 CELL 10 — Logistic Regression Model

```python
class LogisticRegressionModel(nn.Module):
    def __init__(self, input_size):
        super(LogisticRegressionModel, self).__init__()
        self.linear = nn.Linear(input_size, 1)

    def forward(self, x):
        return torch.sigmoid(self.linear(x))
```
**What it does:** Defines a **Logistic Regression** model — the simplest possible neural network: just ONE layer with a sigmoid at the end.

**What is Logistic Regression?**  
It's a mathematical model that draws a straight line (or flat surface in higher dimensions) to separate two classes. It assigns a weight to each feature and adds them up to get a score, then squishes that score through sigmoid to get a probability.

**Real-life analogy:** Like a checklist scoring system:
- URL length > 100? +3 points suspicious
- Has `@` symbol? +5 points suspicious
- Starts with https? -2 points (slightly less suspicious)
- Total score → if above threshold, flag as malicious

That's essentially what logistic regression does, just with weights the AI learns automatically.

**Why try Logistic Regression first?**  
It's fast, interpretable, and gives a baseline. If even this simple model does well, great. If not, we need something more powerful (the ANN).

---

```python
input_size = X_train.shape[1]
```
`X_train.shape[1]` = number of columns = **9** features. So the input layer takes 9 numbers.

```python
model = LogisticRegressionModel(input_size).to(device)
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
```
Same setup as File 2:
- BCELoss for binary classification
- Adam optimiser with learning rate 0.001

---

## 🔷 CELL 11 — Train the Logistic Regression Model

```python
losses = []
num_epochs = 10

for epoch in range(num_epochs):
    model.train()
    epoch_loss = 0

    for Xb, yb in train_loader:
        Xb, yb = Xb.to(device), yb.to(device)
        optimizer.zero_grad()
        preds = model(Xb).squeeze()
        loss = criterion(preds, yb)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()

    losses.append(epoch_loss)
    print(f"Epoch {epoch+1}/{num_epochs} - Loss: {epoch_loss:.4f}")
```
**What it does:** Trains the logistic regression model for 10 epochs.  
This is the same training loop pattern as File 2 — the only differences are:
- `Xb, yb = Xb.to(device), yb.to(device)` — moves each batch to the GPU/CPU. Both features AND labels are moved together (in File 2, this was done slightly differently)
- We store the total epoch loss (not averaged) — small style difference

```python
plt.plot(losses)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss")
plt.show()
```
Draws the training loss curve. Same idea as before — we want to see loss going down.

---

## 🔷 CELL 12 — Evaluate the Logistic Regression Model

```python
model.eval()
y_pred, y_true = [], []
with torch.no_grad():
    for X_batch, y_batch in test_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        outputs = model(X_batch).squeeze()
        y_pred.extend(outputs.round().tolist())
        y_true.extend(y_batch.tolist())

_ = ConfusionMatrixDisplay.from_predictions(y_true, y_pred)
```
**What it does:** Runs the model on the test set and draws a confusion matrix.  
`ConfusionMatrixDisplay.from_predictions(y_true, y_pred)` — a shortcut that builds AND displays the confusion matrix in one step (slightly different from File 2 which did it in two steps).

---

## 🔷 CELL 13 — Logistic Regression Accuracy

```python
from sklearn.metrics import accuracy_score
accuracy = accuracy_score(y_true, y_pred)
print(f"Test Accuracy: {accuracy:.4f}")
```
**Output: `Test Accuracy: 0.7797`**

So the Logistic Regression model gets **77.97% accuracy** — not bad for such a simple model, but we can do better. That's why we build the ANN next.

---

## 🔷 CELL 14 — ANN Model (More Powerful)

```python
class URLClassifier(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )
```
**What it does:** Defines the ANN model using `nn.Sequential` — a cleaner way to stack layers one after another.

**New concept: `nn.Sequential`**  
Instead of defining each layer separately and connecting them manually in `forward()`, `nn.Sequential` lets you list them in order. Data flows through each layer automatically, top to bottom.  
**Real-life analogy:** Like an assembly line — each station (layer) does its job and passes the result to the next station.

---

**Layer by layer breakdown:**

```python
nn.Linear(input_dim, 32)
```
First hidden layer: takes **9 features** → outputs **32 values**.  
(input_dim = 9 = number of URL features)

---

```python
nn.ReLU()
```
ReLU activation — same as before. Turns negatives to 0, lets positives pass through.

---

```python
nn.Dropout(0.3)
```
**New concept! Dropout** — randomly switches off **30%** of neurons during each training step.  
**Why:** This prevents **overfitting** — where the model memorises the training data instead of learning general patterns.  
**Real-life analogy:** Imagine studying for an exam with a study group. If you always rely on the same 3 people for answers, you don't develop your own understanding. Dropout forces different "neurons" to contribute each time, making the whole network more robust.  
**Important:** Dropout is ONLY active during training — during evaluation (`model.eval()`), all neurons are active.

---

```python
nn.Linear(32, 16)
nn.ReLU()
```
Second hidden layer: 32 → 16 values, with ReLU.

---

```python
nn.Linear(16, 1)
nn.Sigmoid()
```
Output layer: 16 → 1 value, squeezed through Sigmoid to give a probability between 0 and 1.

---

```python
    def forward(self, x):
        return self.net(x)
```
The forward pass is now just one line — pass `x` through the entire Sequential stack.

---

```python
model = URLClassifier(X_train.shape[1]).to(device)
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
```
Creates the ANN model.  
Note: `lr=1e-2` = `lr=0.01` — a **10× larger learning rate** than the logistic regression model (which used 0.001). This is a design choice — the ANN needs bigger steps to find good weights quickly with its more complex architecture.

---

## 🔷 CELL 15 — Train the ANN

```python
epochs = 20
losses = []

for epoch in range(epochs):
    model.train()
    epoch_loss = 0

    for Xb, yb in train_loader:
        Xb, yb = Xb.to(device), yb.to(device)
        optimizer.zero_grad()
        preds = model(Xb).squeeze()
        loss = criterion(preds, yb)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()

    losses.append(epoch_loss)
    print(f"Epoch {epoch+1}/{epochs} - Loss: {epoch_loss:.4f}")
```
**Same training loop as before** — 20 epochs this time (vs 10 for logistic regression), giving the ANN more time to learn the complex patterns in the data.

---

## 🔷 CELL 16 — Evaluate the ANN

```python
model.eval()
y_true, y_pred = [], []

with torch.no_grad():
    for Xb, yb in test_loader:
        Xb = Xb.to(device)
        outputs = model(Xb).squeeze().cpu()
        preds = (outputs > 0.5).int()
        y_true.extend(yb.int().tolist())
        y_pred.extend(preds.tolist())
```
**Small difference from before:**
```python
outputs = model(Xb).squeeze().cpu()
```
`.cpu()` — moves the output tensor back from GPU to CPU memory. Needed before converting to a Python list.

```python
preds = (outputs > 0.5).int()
```
**What it does:** Converts probabilities to binary predictions.  
Instead of `.round()` (which rounds 0.5 and above to 1), this explicitly uses a **0.5 threshold**: if the probability is greater than 0.5 → predict malicious (1), else safe (0).  
These two approaches give the same result, just written differently.

---

```python
print(classification_report(y_true, y_pred, target_names=["Benign", "Malicious"]))
```
**Output:**
```
              precision    recall  f1-score   support

      Benign       0.85      0.97      0.90     78585
   Malicious       0.87      0.56      0.68     31285

    accuracy                           0.85    109870
```

**Reading this report:**
- **Benign (safe URLs):**
  - Precision 0.85 — of URLs predicted safe, 85% actually were safe
  - Recall 0.97 — the model correctly identified 97% of all safe URLs ✅

- **Malicious (bad URLs):**
  - Precision 0.87 — of URLs flagged as malicious, 87% actually were malicious ✅
  - Recall 0.56 — BUT it only caught 56% of all actual malicious URLs ❌ — it missed 44%!

**Real-life implication:** The model is good at not falsely accusing safe URLs, but it misses nearly half of the real malicious ones. In cybersecurity, this is a known trade-off — you can tune the threshold to catch more malicious URLs but at the cost of more false alarms.

---

```python
print(confusion_matrix(y_true, y_pred))
```
**Output:**
```
[[76072  2513]
 [13710 17575]]
```
Reading this as a grid:
- **76,072** — correctly identified safe URLs ✅ (True Negatives)
- **2,513** — safe URLs wrongly flagged as malicious ❌ (False Positives)
- **13,710** — malicious URLs missed entirely ❌ (False Negatives — the dangerous ones!)
- **17,575** — correctly caught malicious URLs ✅ (True Positives)

---

## 🔷 CELL 17 — Visualise Confusion Matrix

```python
_ = ConfusionMatrixDisplay.from_predictions(y_true, y_pred)
```
Draws the confusion matrix as a colour-coded grid for easy visual reading.

---

## 🔷 CELL 18 — ANN Final Accuracy

```python
accuracy = accuracy_score(y_true, y_pred)
print(f"Test Accuracy: {accuracy:.4f}")
```
**Output: `Test Accuracy: 0.8523`**

The ANN achieves **85.23% accuracy** — a significant improvement over logistic regression's 77.97%.

---

## 🎯 Summary of What the Whole File Does

| Step | What Happens |
|------|-------------|
| 1 | Load 550,000+ real URLs labelled as phishing or safe |
| 2 | Extract 9 hand-crafted features from each URL (length, dots, special chars, etc.) |
| 3 | Scale features and split 80/20 into train/test |
| 4 | Build and train a **Logistic Regression** model (10 epochs) → 77.97% accuracy |
| 5 | Build and train a more powerful **ANN with Dropout** (20 epochs) → 85.23% accuracy |
| 6 | Compare both models using classification reports and confusion matrices |

**Real-world use case:** Email security filters (like Gmail's spam detector), browser safety warnings, and corporate firewalls use exactly this kind of URL analysis to protect users from phishing attacks in real time.

---

## 🔑 Key New Concepts Introduced in This File

| Concept | What It Is | Why It Matters |
|---------|-----------|----------------|
| **Feature Engineering** | Manually creating meaningful numbers from raw text | Raw URLs can't go straight into AI — we must convert them to numbers first |
| **`tldextract`** | Library to parse URL parts (subdomain, domain, TLD) | Helps detect fake domains masquerading as real ones |
| **`re` (regex)** | Pattern matching in text | Counts special characters efficiently |
| **Logistic Regression** | Single-layer neural network | Simple, fast, interpretable baseline model |
| **`nn.Sequential`** | Cleaner way to stack layers | Makes model definition more readable |
| **Dropout** | Randomly disabling neurons during training | Prevents overfitting — makes the model generalise better |
| **`.cpu()`** | Moves tensor from GPU back to CPU | Required before converting GPU tensors to Python lists |

---

## 🔑 Comparison: Logistic Regression vs ANN

| | Logistic Regression | ANN |
|--|--|--|
| Layers | 1 (input → output) | 2 hidden layers + 1 output layer |
| Epochs trained | 10 | 20 |
| Learning rate | 0.001 | 0.01 |
| Dropout | No | Yes (30%) |
| Test Accuracy | 77.97% | 85.23% |
| Complexity | Very simple | Moderate |
| Speed | Very fast | Slower |
