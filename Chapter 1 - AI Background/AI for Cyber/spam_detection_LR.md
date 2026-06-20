# 📄 File 4: `spam_detection_LR.ipynb` — Line-by-Line 
## What is this whole program doing?

Every day, billions of unwanted messages (spam) flood people's phones and email inboxes — fake prize notifications, phishing texts, scam offers. This program builds an AI that reads an SMS message and decides: **is this spam or a legitimate message (called "ham")?**

**Real-life analogy:** Think of the filter that automatically moves junk mail into your spam folder. That's exactly what this AI does — it reads the text of a message and decides whether it's suspicious or genuine, just like a very experienced spam-spotter who has read thousands of examples of both.

**What makes this file unique compared to the others?**
In Files 1–3, the input data was already numbers (pixel values, transaction amounts, URL lengths). Here, the input is **raw text** — actual words in sentences. Before any AI can work on text, we must first convert those words into numbers. The key new technique here is **TF-IDF**, which we'll explain in detail.

---

## 🔷 CELL 0 (Markdown) — Title

Just a description cell explaining the notebook covers spam detection with PyTorch, including preprocessing, feature extraction, training, and evaluation.

---

## 🔷 CELL 1 — Importing Libraries

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
```
PyTorch and its components — same as all previous files.
- `torch` — the main AI library
- `nn` — neural network building blocks
- `optim` — optimisers (what makes AI learn)
- `DataLoader, Dataset` — for feeding data in batches

---

```python
import pandas as pd
```
Pandas for loading and handling the dataset table — same as Files 2 and 3.

---

```python
from sklearn.model_selection import train_test_split
```
For splitting data into training and test sets — same as Files 2 and 3.

---

```python
from sklearn.feature_extraction.text import TfidfVectorizer
```
**New and most important import in this file!**
`TfidfVectorizer` converts raw text (words, sentences) into numbers using a technique called **TF-IDF**. We'll explain this in full detail when we reach Cell 3.

---

```python
from sklearn.metrics import accuracy_score
```
A simple function that calculates what percentage of predictions were correct.

---

```python
import numpy as np
```
NumPy for numerical array operations — same as before.

---

## 🔷 CELL 2 — Load the Dataset

```python
url = 'https://drive.google.com/uc?id=1uzbhec5TW_OjFr4UUZkoMm0rpyvYdhZw'
data = pd.read_csv(url, encoding='latin-1')
```
**What it does:** Downloads the dataset directly from Google Drive and reads it into a pandas table.
- `encoding='latin-1'` — specifies the text encoding format. SMS datasets sometimes contain special characters (accented letters, symbols) that the default encoding can't handle. `latin-1` is more permissive and handles these without errors.

**Real-life analogy:** Like opening a file that was saved in a slightly unusual format — you need to tell the program which "language" the file is written in so it reads correctly.

---

```python
data = data.rename(columns={'Category': 'label', 'Message': 'text'})
```
**What it does:** Renames the column headers to simpler names.
- `'Category'` → `'label'` (was it spam or ham?)
- `'Message'` → `'text'` (the actual SMS text)

**Why:** The original dataset uses the column name `Category` for the spam/ham label. Renaming to `label` and `text` makes the code easier to read and understand.

---

```python
data = data[['label', 'text']]
```
**What it does:** Keeps only the 2 columns we need (`label` and `text`) and drops any other columns in the original file.

**Real-life analogy:** Like opening a big spreadsheet with 10 columns but only cutting out the 2 columns you actually need.

---

```python
data['label'] = data['label'].map({'spam': 1, 'ham': 0})
```
**What it does:** Converts text labels into numbers:
- `'spam'` → `1` (positive class — what we're trying to detect)
- `'ham'` → `0` (negative class — legitimate messages)

**Why:** AI models work with numbers, not words. The `.map()` function replaces every occurrence of `'spam'` with `1` and `'ham'` with `0` throughout the column.

**Real-life analogy:** Like converting a yes/no survey into 1s and 0s so you can do maths on it.

---

```python
print(f"Dataset shape: {data.shape}")
data.head()
```
**Output:** `Dataset shape: (5572, 2)`

This tells us the dataset has **5,572 SMS messages** and **2 columns** (label and text).

`data.head()` shows the first 5 rows:
```
label  text
0      Go until jurong point, crazy.. Available only ...   ← ham (legitimate)
0      Ok lar... Joking wif u oni...                       ← ham
1      Free entry in 2 a wkly comp to win FA Cup fina...  ← spam
0      U dun say so early hor...                           ← ham
0      Nah I don't think he goes to usf...                 ← ham
```

You can already see the pattern — the spam message (label=1) contains typical spam phrases like "Free entry", "win", "FA Cup finals."

---

## 🔷 CELL 3 — Convert Text to Numbers with TF-IDF ⭐ (Most Important Cell)

This is the most unique and important part of this notebook. We need to convert raw text messages into numbers the AI can process.

```python
vectorizer = TfidfVectorizer(max_features=3000)
X = vectorizer.fit_transform(data['text']).toarray()
```

### What is TF-IDF?

**TF-IDF = Term Frequency × Inverse Document Frequency**

It converts each message into a list of 3,000 numbers — one number per word from a vocabulary of 3,000 common words. Each number represents how important that word is in that message.

Let's break it down:

**Term Frequency (TF):** How often does a word appear in THIS message?
- If "free" appears 3 times in a 10-word message → TF = 3/10 = 0.3
- A word that appears a lot in this message is probably important to it

**Inverse Document Frequency (IDF):** How rare is this word across ALL messages?
- Words like "the", "is", "a" appear in every message → low IDF (not informative)
- Words like "FREE", "WIN", "PRIZE" only appear in spam → high IDF (very informative)
- Rare words get a higher score because they're more distinctive

**TF-IDF = TF × IDF:** A word gets a high score if it appears often in THIS message AND is rare across all messages. This means common filler words ("the", "and") get near-zero scores, while distinctive words ("win", "click", "prize") get high scores.

**Real-life analogy:** Imagine you're a detective reading reports. The word "the" appears in every report — it tells you nothing. But the word "ransom" only appears in certain reports — its presence is very significant. TF-IDF is exactly this intuition, turned into maths.

---

```python
vectorizer = TfidfVectorizer(max_features=3000)
```
Creates the TF-IDF converter. `max_features=3000` means:
- It looks at the entire dataset and finds the 3,000 most commonly occurring words
- Each message is then represented as a list of 3,000 numbers

**Why 3,000?** It's a balance — too few words and you miss important signals; too many and the model becomes slow and might overfit.

---

```python
X = vectorizer.fit_transform(data['text']).toarray()
```
- `fit_transform(data['text'])` — first scans all 5,572 messages to build the vocabulary of 3,000 words (`fit`), then converts every message into a 3,000-number vector (`transform`)
- `.toarray()` — TF-IDF produces a "sparse matrix" (a memory-efficient format that only stores non-zero values). `.toarray()` converts it to a regular NumPy array

**Result:** `X` is a table of shape **(5572 rows × 3000 columns)**
- Each row = one SMS message
- Each column = one word from the vocabulary
- Each value = the TF-IDF score of that word in that message (0 if the word doesn't appear)

**Example (simplified):**

| Message | "free" | "win" | "the" | "prize" | "hello" | ... |
|---------|--------|-------|-------|---------|---------|-----|
| "Free win prize!" | 0.8 | 0.7 | 0.0 | 0.9 | 0.0 | ... |
| "Hello how are you" | 0.0 | 0.0 | 0.1 | 0.0 | 0.6 | ... |

The spam message has high scores for "free", "win", "prize". The legitimate message has zeros for those words. The AI learns these patterns.

---

```python
y = data['label'].values
```
Extracts the labels (0 or 1) as a NumPy array. `.values` converts from pandas Series to NumPy array.

---

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
```
Splits into 80% training (4,457 messages) and 20% testing (1,115 messages).

**Note:** No `stratify=y` here unlike Files 2 and 3. This is fine for smaller, more balanced datasets like this one.

**Output confirms:**
```
Training samples: 4457, Testing samples: 1115
```

---

## 🔷 CELL 4 — PyTorch Dataset and DataLoader

```python
class SpamDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
```
**What it does:** Creates a custom PyTorch Dataset — identical pattern to `URLDataset` in File 3.
- Converts NumPy arrays to PyTorch tensors in `__init__`
- `__len__` returns the number of messages
- `__getitem__` fetches one message and its label by index

---

```python
train_data = SpamDataset(X_train, y_train)
test_data  = SpamDataset(X_test,  y_test)

train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
test_loader  = DataLoader(test_data,  batch_size=32, shuffle=False)
```
Creates DataLoaders serving **batches of 32 messages** at a time.
- `shuffle=True` for training — prevents order memorisation
- `shuffle=False` for testing — order doesn't matter

---

## 🔷 CELL 5 — Define the Logistic Regression Model

```python
class LogisticRegressionModel(nn.Module):
    def __init__(self, input_size):
        super(LogisticRegressionModel, self).__init__()
        self.linear = nn.Linear(input_size, 1)

    def forward(self, x):
        return torch.sigmoid(self.linear(x))
```
**What it does:** Same exact Logistic Regression model as in File 3 — one single linear layer followed by sigmoid.

- Input: **3,000 features** (one TF-IDF score per word)
- Output: **1 probability** (0 = ham, 1 = spam)

**Why Logistic Regression for text?** Despite being a simple model, Logistic Regression works surprisingly well for text classification because TF-IDF already does most of the heavy lifting — it converts text into informative numerical features. The LR model just needs to learn which words (features) are most indicative of spam.

**Real-life analogy:** After TF-IDF has already identified that "FREE", "WIN", and "PRIZE" are strongly present in a message, the Logistic Regression just needs to learn "if those words score high → it's probably spam." That's a simple pattern, so a simple model works well.

---

```python
input_size = X_train.shape[1]
```
`X_train.shape[1]` = number of columns = **3,000** (the TF-IDF features).

---

```python
model = LogisticRegressionModel(input_size)
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
```
- **No `.to(device)` here** — the model stays on CPU (no GPU selection in this notebook, unlike File 3)
- `BCELoss` — binary cross-entropy, same as Files 2 and 3 (binary classification: spam or ham)
- `Adam` with `lr=0.001` — same optimiser as before

---

## 🔷 CELL 6 — Train the Model

```python
num_epochs = 10
for epoch in range(num_epochs):
    model.train()
    epoch_loss = 0
    for X_batch, y_batch in train_loader:
        optimizer.zero_grad()
        outputs = model(X_batch).squeeze()
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    print(f"Epoch {epoch+1}/{num_epochs}, Loss: {epoch_loss / len(train_loader):.4f}")
```
**What it does:** Trains the model for 10 epochs. This is the same training loop seen in every previous file — the pattern never changes:

1. `model.train()` — set to training mode
2. Loop through batches
3. `zero_grad()` — clear old gradients
4. Forward pass — get predictions
5. Calculate loss
6. `backward()` — backpropagation
7. `optimizer.step()` — update weights
8. Track total loss

**One difference from File 3:** Here `epoch_loss / len(train_loader)` computes the **average** loss per batch (same as File 2), while File 3 stored the raw total loss. The result is more comparable across runs.

**Training output:**
```
Epoch 1/10,  Loss: 0.6331   ← high loss at start
Epoch 2/10,  Loss: 0.5343
Epoch 3/10,  Loss: 0.4627
...
Epoch 10/10, Loss: 0.2487   ← much lower — model is learning
```

The loss starts high (0.6331) and steadily decreases to 0.2487 over 10 epochs. The model is clearly learning to distinguish spam from ham.

**Why does this start at a higher loss than Files 2 and 3?**
The input is more complex — 3,000 features instead of 9 or 30. The model needs more steps to find the right weights for all 3,000 word scores.

---

## 🔷 CELL 7 — Evaluate the Model

```python
model.eval()
y_pred, y_true = [], []
with torch.no_grad():
    for X_batch, y_batch in test_loader:
        outputs = model(X_batch).squeeze()
        y_pred.extend(outputs.round().tolist())
        y_true.extend(y_batch.tolist())
```
**What it does:** Runs the model on the 1,115 unseen test messages.
- `model.eval()` — evaluation mode
- `torch.no_grad()` — no gradient calculation needed
- `outputs.round()` — rounds probabilities to 0 or 1 (threshold = 0.5)
- No `.to(device)` here since the model is on CPU

**Note:** Unlike File 3's ANN evaluation, there's no `.cpu()` call here — because the model was never moved to GPU in the first place, so everything is already on CPU.

---

```python
accuracy = accuracy_score(y_true, y_pred)
print(f"Test Accuracy: {accuracy:.4f}")
```
**Output: `Test Accuracy: 0.9157`**

The model achieves **91.57% accuracy** — correctly classifying 91.57% of the 1,115 test messages as spam or ham.

**Is 91.57% good?** For a simple Logistic Regression model with basic TF-IDF features on just 5,572 messages, this is excellent. More sophisticated systems (like Gmail's spam filter) use much larger datasets and more complex models to get to 99%+.

---

## 🎯 Summary of What the Whole File Does

| Step | What Happens |
|------|-------------|
| 1 | Load 5,572 real SMS messages labelled spam or ham |
| 2 | Convert text to numbers using TF-IDF (3,000-word vocabulary) |
| 3 | Split 80% training (4,457) / 20% testing (1,115) |
| 4 | Build a simple Logistic Regression model (3,000 → 1) |
| 5 | Train for 10 epochs, loss drops from 0.6331 to 0.2487 |
| 6 | Evaluate on test set → 91.57% accuracy |

**Real-world use case:** This is the core of every spam filter — Gmail, Outlook, iMessage spam detection. They all convert message text into numerical features (like TF-IDF) and then classify using ML models. Real systems add many more features (sender reputation, links, attachments) and use much larger training sets.

---

## 🔑 Key New Concept: TF-IDF (The Star of This File)

| Term | What It Measures | Example |
|------|-----------------|---------|
| **Term Frequency (TF)** | How often a word appears in THIS message | "free" appears 3× in 10 words → TF = 0.3 |
| **Inverse Document Frequency (IDF)** | How rare the word is across ALL messages | "free" only in 50/5572 messages → high IDF |
| **TF-IDF** | TF × IDF combined score | High if word is frequent here AND rare elsewhere |

**Why not just count words?** Simple word counts don't distinguish important words from common ones. "The" appears everywhere and means nothing. TF-IDF automatically down-weights common words and up-weights rare, distinctive ones.

---

## 🔑 How All 4 Files Compare

| | File 1 (CAPTCHA) | File 2 (Fraud) | File 3 (Malicious URL) | File 4 (Spam) |
|--|--|--|--|--|
| **Input type** | Images (pixels) | Table (numbers) | Table (engineered numbers) | Text (words) |
| **Feature method** | Raw pixels → CNN | Raw numbers | Hand-crafted URL features | TF-IDF vectorisation |
| **Model** | CNN (3 conv layers) | ANN (3 hidden layers) | LR + ANN | Logistic Regression |
| **Output** | 3 digits (0–9 each) | Fraud probability | Malicious probability | Spam probability |
| **Loss function** | CrossEntropyLoss | BCELoss | BCELoss | BCELoss |
| **Epochs** | 10 | 20 | 10 (LR) / 20 (ANN) | 10 |
| **Accuracy** | Very high (low loss) | 85%+ | 77.97% LR / 85.23% ANN | 91.57% |
| **Key challenge** | Reading distorted images | Class imbalance (rare fraud) | Extracting features from URLs | Converting text to numbers |
