# 📄 File 2: `Fraud_detection_.ipynb` — Line-by-Line Explanation 

## What is this whole program doing?

This program builds an AI system that detects **credit card fraud**. Imagine millions of credit card transactions happening every day — most are genuine (you buying groceries), but a tiny fraction are fraud (a criminal using your card). This AI learns from past transaction data to automatically flag suspicious ones.

**Real-life analogy:** Like a bank employee who has studied thousands of past fraud cases and can now spot suspicious patterns in new transactions — except this is done automatically by AI, in milliseconds.

---

## 🔷 CELL 0 — Importing Libraries (Tools we need)

```python
import pandas as pd
```
**What it does:** Imports `pandas`, nicknamed `pd` — the go-to library for handling tables of data (like Excel spreadsheets in Python).  
**Why:** Our fraud dataset is a big table with rows (transactions) and columns (features like amount, time, etc.). Pandas lets us load, filter, and manipulate this table easily.  
**Real-life analogy:** Think of pandas as Excel, but controlled by code.

---

```python
from sklearn.model_selection import train_test_split
```
**What it does:** Imports a function that splits our data into a **training set** and a **test set**.  
**Why:** We need to keep some data completely hidden from the AI during training, so we can fairly test it afterwards.  
**Real-life analogy:** A teacher splits exam questions — some for practice, some held back for the real test.

---

```python
from sklearn.preprocessing import StandardScaler
```
**What it does:** Imports a tool that **normalises** (rescales) numbers so they're all on a similar scale.  
**Why:** Some features might be in the thousands (transaction amount in pounds) while others are small decimals. If one feature is 10,000× bigger than another, the AI pays too much attention to it. Scaling levels the playing field.  
**Real-life analogy:** Comparing heights and weights — if you measure height in millimetres and weight in kilograms, the height numbers will dominate unfairly. You'd convert to the same unit.

---

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
```
**What it does:** Imports PyTorch — same as File 1. The AI building toolkit.
- `nn` — neural network building blocks
- `optim` — optimisers (what makes the AI learn)
- `DataLoader` — feeds data in batches
- `TensorDataset` — wraps data into PyTorch's format

---

```python
from sklearn.metrics import classification_report, roc_auc_score, roc_curve, confusion_matrix, ConfusionMatrixDisplay
```
**What it does:** Imports several performance measurement tools:
- `classification_report` — shows precision, recall, F1-score for each class (genuine/fraud)
- `roc_auc_score` — a single number (0 to 1) summarising how good the model is overall
- `roc_curve` — data to draw the ROC curve graph
- `confusion_matrix` / `ConfusionMatrixDisplay` — table showing right/wrong predictions

**Real-life analogy:** Like different grading tools after an exam — one gives the overall score, another breaks down which specific questions were answered well.

---

```python
from imblearn.over_sampling import SMOTE
```
**What it does:** Imports **SMOTE** (Synthetic Minority Over-sampling TEchnique) from the `imblearn` (imbalanced-learn) library.  
**Why this is critical:** In real fraud datasets, genuine transactions are extremely common and fraud is very rare — maybe 99.9% genuine, 0.1% fraud. If you train an AI on this, it learns to just say "genuine" every time and still gets 99.9% accuracy — but it never catches fraud!  
SMOTE fixes this by **artificially creating new fraud examples** so both classes are balanced.  
**Real-life analogy:** Imagine teaching someone to spot counterfeit notes, but you only show them 2 fake notes and 10,000 real ones. They'll just learn to say "real" every time. SMOTE creates extra practice examples of the fake note.

---

```python
import matplotlib.pyplot as plt
import numpy as np
```
Plotting library (to draw graphs) and NumPy (fast number operations) — same as File 1.

---

## 🔷 CELL 1 — Load and Preprocess the Data

```python
data = pd.read_csv('https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv')
```
**What it does:** Downloads and loads the **Credit Card Fraud dataset** directly from the internet into a pandas table (called a DataFrame).  
This is a famous public dataset with ~284,000 real credit card transactions from European cardholders in 2013, where 492 were fraud.  
**Real-life analogy:** Like downloading a CSV file from Google Drive and opening it in Excel.

---

```python
X = data.drop(columns=['Class'], axis=1)
y = data['Class']
```
**What it does:** Splits the table into:
- `X` — the **features** (all columns except 'Class') — everything the AI uses to make a decision: transaction time, amount, and 28 anonymised features (V1–V28)
- `y` — the **labels/target** (just the 'Class' column) — 0 = genuine, 1 = fraud

**Real-life analogy:** `X` is the patient's symptoms; `y` is the diagnosis (sick or healthy). The AI learns to predict the diagnosis from the symptoms.

---

```python
smote = SMOTE(random_state=42)
X, y = smote.fit_resample(X, y)
```
**What it does:** Applies SMOTE to balance the dataset.
- `random_state=42` — sets a fixed random seed so results are reproducible (42 is a commonly used arbitrary number)
- `fit_resample` — analyses the minority class (fraud) and generates synthetic new fraud examples until both classes have equal numbers

**After SMOTE:** Instead of 284,000 genuine + 492 fraud, we get roughly 284,000 genuine + 284,000 synthetic fraud examples.

---

```python
scaler = StandardScaler()
X[['Amount', 'Time']] = scaler.fit_transform(X[['Amount', 'Time']])
```
**What it does:** Normalises only the `Amount` and `Time` columns.
- `fit_transform` — first calculates the mean and standard deviation of these columns (`fit`), then rescales them (`transform`) so they have mean=0 and standard deviation=1
- The other 28 columns (V1–V28) are already pre-scaled in the dataset

**Real-life analogy:** If `Amount` ranges from £0 to £25,000 and `Time` ranges from 0 to 172,792 seconds, these big numbers would unfairly dominate the AI's decisions. Scaling makes them comparable to the V1–V28 features.

---

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
```
**What it does:** Splits data into 80% training, 20% testing.
- `test_size=0.2` — 20% goes to the test set, 80% to training
- `stratify=y` — ensures both train and test sets have the same ratio of genuine:fraud (important after SMOTE)
- `random_state=42` — fixed seed for reproducibility

---

```python
train_dataset = TensorDataset(torch.tensor(X_train.values, dtype=torch.float32),
                              torch.tensor(y_train.values, dtype=torch.float32))
test_dataset  = TensorDataset(torch.tensor(X_test.values,  dtype=torch.float32),
                              torch.tensor(y_test.values,  dtype=torch.float32))
```
**What it does:** Converts the pandas DataFrames into PyTorch Tensors (PyTorch's version of arrays) and wraps them in `TensorDataset` objects.
- `.values` — extracts the raw numbers from a pandas DataFrame
- `dtype=torch.float32` — converts to 32-bit floating point numbers (standard for neural networks)

---

```python
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader  = DataLoader(test_dataset,  batch_size=64, shuffle=False)
```
**What it does:** Creates DataLoaders that serve data in **batches of 64** transactions at a time.
- `shuffle=True` — randomly shuffles training data each epoch (prevents pattern memorisation)
- `shuffle=False` — test data order doesn't matter

---

## 🔷 CELL 2 — Define the Neural Network (ANN Architecture)

```python
class FraudDetectionANN(nn.Module):
    def __init__(self):
        super(FraudDetectionANN, self).__init__()
```
Creates a new neural network class. `super().__init__()` is the required PyTorch setup call.

---

```python
        self.hidden1 = nn.Linear(30, 64)  # Input layer with 30 features
```
**What it does:** First layer — takes **30 input features** (all columns in X) and outputs **64 values**.  
**Why 30?** The dataset has 30 columns: Time, Amount, and V1–V28.  
**Why 64?** This is a design choice — more neurons = more capacity to learn complex patterns.

**Real-life analogy:** Imagine 30 detectives each looking at one piece of evidence (one feature), and together they report their findings to 64 analysts who start identifying patterns.

---

```python
        self.hidden2 = nn.Linear(64, 32)
        self.hidden3 = nn.Linear(32, 16)
```
**What it does:** Second and third hidden layers — progressively compressing the information.
- Layer 2: 64 → 32 (narrowing down the important patterns)
- Layer 3: 32 → 16 (further distilling)

**Real-life analogy:** The 64 analysts pass their summary to 32 senior analysts, who then narrow it down to 16 key findings.

---

```python
        self.output = nn.Linear(16, 1)  # Output layer with 1 neuron
```
**What it does:** The final output layer — takes 16 values and produces **1 output number**.  
**Why 1?** This is binary classification: fraud (1) or not fraud (0). We only need a single probability score.

---

```python
    def forward(self, x):
        x = torch.relu(self.hidden1(x))
        x = torch.relu(self.hidden2(x))
        x = torch.relu(self.hidden3(x))
```
**What it does:** The forward pass — data flows through each layer.
- `torch.relu(...)` — the ReLU activation function. Any negative number becomes 0; positive numbers stay as-is.
- **Why ReLU?** Without activation functions, the network is just doing simple maths (matrix multiplication). ReLU adds non-linearity — letting the network learn complex, curved decision boundaries.

**Real-life analogy:** ReLU is like a filter: "if this signal is positive, pass it on; if negative, ignore it." This mimics how real brain neurons only fire when stimulated enough.

---

```python
        x = torch.sigmoid(self.output(x))
        return x
```
**What it does:** The output layer uses **Sigmoid** instead of ReLU.
- Sigmoid squishes any number into the range **(0, 1)** — perfect for a probability
- Output close to 1 = likely fraud; close to 0 = likely genuine

**Real-life analogy:** It's like asking "how confident are you this is fraud?" and getting an answer like "87% sure" rather than just yes/no.

---

```python
model = FraudDetectionANN()
```
Creates an actual instance of the model — like building one physical copy from the blueprint.

---

## 🔷 CELL 3 — Train the Model

```python
optimizer = optim.Adam(model.parameters(), lr=0.001)
```
**What it does:** Creates the Adam optimiser with learning rate 0.001 — same concept as File 1. It adjusts the model's weights after each batch to reduce error.

---

```python
criterion = nn.BCELoss()  # Binary Cross-Entropy Loss
```
**What it does:** The **loss function** for binary classification.  
**BCELoss** = Binary Cross-Entropy Loss. It measures how far the predicted probability (e.g., 0.87) is from the true label (1 for fraud, 0 for genuine).  
- If model predicts 0.87 and true answer is 1 → small loss (good)
- If model predicts 0.10 and true answer is 1 → large loss (bad, missed fraud)

**Why BCELoss and not CrossEntropyLoss?** In File 1 we had 10 classes (digits 0–9). Here we have only 2 classes (fraud/genuine), and the output is a single sigmoid probability. BCELoss is the right tool for this case.

---

```python
training_losses = []
```
An empty list to store the average loss after each epoch — used later to plot a graph.

---

```python
epochs = 20
for epoch in range(epochs):
```
**What is an epoch?** One complete pass through all training data. We do this 20 times total.

---

```python
    model.train()
    total_loss = 0
    for X_batch, y_batch in train_loader:
```
- `model.train()` — switches model to training mode
- Loops through all batches (each batch = 64 transactions)

---

```python
        optimizer.zero_grad()
        outputs = model(X_batch).squeeze()
```
- `zero_grad()` — clears old gradients (must do before each batch)
- `model(X_batch)` — runs the batch through the network, getting predictions
- `.squeeze()` — removes an unnecessary extra dimension. The model outputs shape `(64, 1)` but we need `(64,)` to match `y_batch`

**Real-life analogy:** `.squeeze()` is like removing an empty outer envelope — the letter (data) stays the same, you just remove the wrapper.

---

```python
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
```
- `criterion(outputs, y_batch)` — calculates how wrong the predictions are
- `loss.backward()` — backpropagation: figures out how to adjust each weight
- `optimizer.step()` — actually adjusts the weights
- `total_loss += loss.item()` — accumulates the loss for this epoch

---

```python
    avg_loss = total_loss / len(train_loader)
    training_losses.append(avg_loss)
    print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")
```
- Calculates average loss across all batches in this epoch
- Stores it in the list
- Prints it so you can watch training progress

The output shows loss decreasing from **0.0280** (Epoch 1) to **0.0133** (Epoch 20) — the model is learning!

---

## 🔷 CELL 4 — Plot Training Loss & Collect Predictions

```python
plt.figure(figsize=(10, 5))
plt.plot(range(1, epochs + 1), training_losses, marker='o', linestyle='-', color='b')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training Loss Curve')
plt.grid()
plt.show()
```
**What it does:** Draws the training loss curve — a line graph showing how loss decreased across 20 epochs.
- `marker='o'` — puts a dot at each epoch point
- `linestyle='-'` — connects dots with a line
- `plt.grid()` — adds grid lines for readability

**Why is this useful?** If loss keeps going down smoothly, the model is learning well. If it stays flat or goes up, something is wrong.

---

```python
model.eval()
y_pred, y_true, y_scores = [], [], []
with torch.no_grad():
    for X_batch, y_batch in test_loader:
        outputs = model(X_batch).squeeze()
        y_scores.extend(outputs.numpy())
        y_pred.extend(outputs.round().tolist())
        y_true.extend(y_batch.tolist())
```
**What it does:** Runs the trained model on the **test set** (data it has never seen).

- `model.eval()` — switches to evaluation mode (disables dropout, etc.)
- `torch.no_grad()` — no gradient calculation needed (saves memory/time)
- `y_scores` — raw probability scores (e.g., 0.87) — used for ROC curve
- `y_pred` — rounded predictions: 0 or 1 (e.g., 0.87 → 1 = fraud)
- `y_true` — the actual correct labels

`.extend()` adds multiple items to a list at once (like `append` but for multiple items).

---

## 🔷 CELL 5 — Measure Performance

```python
print(classification_report(y_true, y_pred))
```
**What it does:** Prints a detailed performance report showing:
- **Precision** — of all transactions flagged as fraud, how many actually were fraud? (Avoids false alarms)
- **Recall** — of all actual fraud cases, how many did the model catch? (Avoids missing fraud)
- **F1-score** — a single number balancing precision and recall
- **Support** — how many samples of each class

**Real-life analogy:**
- High Precision = few innocent people wrongly accused of fraud
- High Recall = few actual fraudsters let off the hook
- In fraud detection, **Recall matters more** — missing real fraud is very costly

---

```python
print(f"ROC-AUC: {roc_auc_score(y_true, y_scores):.4f}")
```
**What it does:** Prints the **ROC-AUC score** — a number from 0.5 to 1.0.
- 1.0 = perfect model
- 0.5 = no better than random guessing
- Typical good fraud models score above 0.95

---

```python
fpr, tpr, _ = roc_curve(y_true, y_scores)
plt.plot(fpr, tpr, color='blue', label=f'ROC Curve (AUC = {roc_auc_score(y_true, y_scores):.4f})')
plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
```
**What it does:** Draws the **ROC Curve** — a graph showing the trade-off between:
- **True Positive Rate (TPR)** = % of real fraud cases caught (Recall)
- **False Positive Rate (FPR)** = % of genuine transactions wrongly flagged as fraud

The diagonal dashed line (`[0,1],[0,1]`) = random guessing baseline. A good model's curve bows far above this line toward the top-left corner.

**Real-life analogy:** Imagine a security guard at a door. If they're very strict (flag everyone), they'll catch all criminals (high TPR) but also annoy innocent people (high FPR). The ROC curve shows every possible balance point between these two.

---

```python
cm = confusion_matrix(y_true, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Genuine', 'Fraudulent'])
disp.plot(cmap=plt.cm.Blues)
plt.title('Confusion Matrix')
plt.show()
```
**What it does:** Draws a **Confusion Matrix** — a 2×2 grid showing:

|  | Predicted Genuine | Predicted Fraud |
|--|--|--|
| **Actually Genuine** | True Negative ✅ | False Positive ❌ |
| **Actually Fraud** | False Negative ❌ | True Positive ✅ |

- **True Negative** — correctly identified as genuine (good)
- **True Positive** — correctly identified as fraud (good)
- **False Positive** — genuine flagged as fraud (bad — customer inconvenience)
- **False Negative** — fraud missed entirely (worst case — financial loss)

`cmap=plt.cm.Blues` — colours the matrix in blue shades (darker = higher count).

---

## 🎯 Summary of What the Whole File Does

| Step | What Happens |
|------|-------------|
| 1 | Load 284,000+ real credit card transactions from the internet |
| 2 | Balance the data using SMOTE (fix the fraud/genuine imbalance) |
| 3 | Normalise the Amount and Time features |
| 4 | Split into 80% training / 20% testing |
| 5 | Build a 4-layer Artificial Neural Network (ANN) |
| 6 | Train it for 20 epochs using Binary Cross-Entropy loss |
| 7 | Evaluate with classification report, ROC-AUC score, ROC curve, and confusion matrix |

**Real-world use case:** This is exactly how banks like Visa, Mastercard, and PayPal build fraud detection systems that protect your card in real time — every transaction is scored in milliseconds.

---

## 🔑 Key Differences from File 1 (CAPTCHA)

| | File 1 (CAPTCHA) | File 2 (Fraud Detection) |
|--|--|--|
| Input data | Images (pixels) | Tabular data (numbers in a table) |
| Model type | CNN (Convolutional Neural Network) | ANN (standard Artificial Neural Network) |
| Output | 3 separate digit predictions (0–9 each) | 1 probability (fraud or genuine) |
| Loss function | CrossEntropyLoss (multi-class) | BCELoss (binary) |
| Output activation | None (raw scores) | Sigmoid (probability 0–1) |
| Key challenge | Reading distorted images | Handling severely imbalanced classes |
