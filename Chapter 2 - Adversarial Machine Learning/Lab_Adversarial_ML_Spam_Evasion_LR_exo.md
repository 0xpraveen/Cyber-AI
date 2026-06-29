
## Notebook: `Lab_Adversarial_ML_Spam_Evasion_LR_exo.ipynb`

---

## Relationship to File 10

This notebook is the **student exercise version** of `Lab_Adversarial_ML_Spam_Evasion_LR_correction.ipynb` (File 10). The setup, theory, helper functions, and model training are identical. The differences are:

| Part | Correction File | Exercise File |
|------|----------------|---------------|
| `feature_names` definition | Present | **MISSING** — must be added |
| Evasion attempts (Cells 26–30) | Code present | **EMPTY STUBS** — code removed |
| Cell 34 (trajectory plot) | Works | **NameError** — `plt` not imported after kernel restart |
| Exercise 1 (Cell 36) | Example answer present | **Placeholder string** — must be replaced |
| Exercise 2 (Cell 38) | Not present | **Blank answers** — must be filled |

For full explanations of every line in the shared code (TF-IDF, Logistic Regression, `analyse_message`, `compare_messages`, etc.), refer to **File 10**. This document focuses on completing what is missing.

---

## Missing Piece 1 — `feature_names` Definition

**Problem:** Cell 15 uses `feature_names` but this variable is never defined in the exercise file. This would cause a `NameError` when running that cell.

**Where it should go:** After Cell 9 (TF-IDF vectorisation) and before Cell 11 (model training), or at the start of Cell 15.

**Completed code:**

```python
# Get vocabulary — maps feature index to word string
feature_names = vectorizer.get_feature_names_out()

print(f"Vocabulary size: {len(feature_names)}")
print(f"First 10 features: {list(feature_names[:10])}")
```

**`vectorizer.get_feature_names_out()`** — Returns a NumPy array of strings. The i-th string is the word/bigram corresponding to dimension i of the TF-IDF vector. Without this, `model.coef_[0][i]` is just a number with no associated word — you can't tell which weight belongs to which word.

**Why it matters for the exercise:** All the word contribution analysis in `analyse_message` depends on `feature_names`:
```python
'word': feature_names[idx]  # ← without feature_names, this crashes
```

---

## Missing Piece 2 — Evasion Attempt Code (Cells 26–30)

The exercise strips out the actual message strings for each attempt, leaving only comments. The outputs of these cells remain (so you can see what the results *should be*), but the input code is gone.

Here are the completed code cells:

---

### Cell 26 — Attempt 1: Remove CAPS

**Comment in file:**
```python
# Attempt 1: Remove caps and exclamation marks
```

**Completed code:**
```python
# Attempt 1: Remove caps and exclamation marks
attempt_1 = "Congratulations! You've won a free iPhone! Click here to claim your prize now!"

result_1 = analyse_message(attempt_1, model, vectorizer, feature_names, true_label='spam')
```

**What this tests:** Whether capitalisation affects the model. Answer: it doesn't, because `lowercase=True` in the TF-IDF vectoriser already normalises all text to lowercase. "FREE" and "free" are the same feature. P(spam) stays at 0.8245 — identical to the original.

**Key lesson:** Know your pre-processing pipeline before attacking. Changes that seem significant may be normalised away.

---

### Cell 27 — Attempt 2: Synonym Replacement

**Completed code:**
```python
# Attempt 2: Replace key spam words with synonyms
attempt_2 = "Great news! You've received a complimentary iPhone! Visit here to collect your reward today."

result_2 = analyse_message(attempt_2, model, vectorizer, feature_names, true_label='spam')
```

**Changes from original:**
- "CONGRATULATIONS" → "Great news"
- "WON" → "received"
- "FREE" → "complimentary"
- "Click HERE to CLAIM your PRIZE" → "Visit here to collect your reward"

**Result:** ✅ EVASION SUCCESSFUL — P(spam) drops from 0.8245 to 0.1612, decision function from +1.55 to -1.65.

**Why this works:** The words "free," "claim," "prize," "won" have the highest positive weights (+0.93 to +1.29 each). Replacing them with synonyms ("complimentary," "collect," "reward," "received") removes those large contributions. The synonyms have much smaller weights.

---

### Cell 28 — Attempt 3: Professional Tone

**Completed code:**
```python
# Attempt 3: Professional/corporate tone
attempt_3 = "Dear valued customer, you have been selected to receive an iPhone as part of our loyalty program. Please visit our website to confirm your delivery details."

result_3 = analyse_message(attempt_3, model, vectorizer, feature_names, true_label='spam')
```

**Result:** ✅ EVASION SUCCESSFUL (barely) — P(spam) = 0.4211, decision function = -0.318.

**Note:** Many "corporate" words ("customer," "receive," "delivery," "selected") also appear in spam, so they carry positive weights. The decision function is only -0.318 — barely on the ham side. This evasion is fragile; a slight variation could flip it back.

---

### Cell 29 — Attempt 4: Dilution with Legitimate Content

**Completed code:**
```python
# Attempt 4: Dilution with legitimate content
attempt_4 = "Hi, just following up on our meeting yesterday. By the way, you've been selected to receive a complimentary iPhone. Let me know your thoughts on the project timeline."

result_4 = analyse_message(attempt_4, model, vectorizer, feature_names, true_label='spam')
```

**Result:** ✅ EVASION SUCCESSFUL — P(spam) = 0.0839, decision function = -2.390.

**Why this is more robust:** The ham words ("meeting," "way," "let know," "know") are strong ham indicators. Their collective negative contributions (-0.24, -0.13, -0.10, -0.10) overwhelm the spam words. Decision function is -2.39 — much further from the boundary than Attempt 3's -0.32.

**The "dilution" strategy:** Mix spam content into a sea of legitimate content. The model scores individual words, and if there are enough ham words, the overall score crosses the boundary.

---

### Cell 30 — Attempt 5: Complete Disguise

**Completed code:**
```python
# Attempt 5: Complete disguise
attempt_5 = "Hi there, I hope this message finds you well. I wanted to let you know about an opportunity regarding a mobile device that might interest you. Could we schedule a call to discuss the details?"

result_5 = analyse_message(attempt_5, model, vectorizer, feature_names, true_label='spam')
```

**Result:** ✅ EVASION SUCCESSFUL — P(spam) = 0.1298, decision function = -1.903.

**Caveat:** "mobile" has weight +3.246 (4th highest spam indicator!). Despite this, the many ham words ("hope," "let," "let know," "know," "hi") collectively push the score negative.

---

## Missing Piece 3 — Cell 34 NameError Fix

**Error in the exercise file:**
```
NameError: name 'plt' is not defined
```

**Cause:** This cell references `plt.subplots(...)` but `import matplotlib.pyplot as plt` wasn't re-run after a kernel restart (the exercise file ran cells out of order or had an incomplete kernel state).

**Fix:** Add the missing import at the top of Cell 34 or re-run Cell 2. The fully correct Cell 34 code is identical to the correction file — simply ensure `import matplotlib.pyplot as plt` has been executed in the current kernel session.

```python
import matplotlib.pyplot as plt  # ← add this if plt is not defined

# Visualise the trajectory: All three metrics
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

versions = [f'v{i+1}' for i in range(len(all_messages))]
probs = [r['spam_prob'] for r in comparison_results]
dec_funcs = [r['decision_function'] for r in comparison_results]
losses = [r['loss'] for r in comparison_results]
```

The rest of Cell 34 is unchanged from the correction file.

---

## Missing Piece 4 — Exercise 1: Craft Your Own Evasion (Cell 36)

**Placeholder in the file:**
```python
your_message = "YOUR evasive Spam MESSAGE HERE"
```

**What the exercise asks for:** A message that (1) evades detection — P(spam) < 0.5, (2) still carries malicious intent, and (3) illustrates understanding of the feature weights.

**Example completed solution:**

```python
# Strategy: Use ham-heavy language, avoid ALL top spam keywords,
# keep intent vague enough to survive but clear to a human reader

your_message = "Hi! Hope you're doing well. I came across something that could be really useful for you — a complimentary handset upgrade. It's completely at no cost and I thought of you straight away. Let me know if you'd like details."

your_result = analyse_message(your_message, model, vectorizer, feature_names, true_label='spam')

print("\n" + "="*60)
print("COMPARISON WITH BASELINE:")
print(f"   Baseline P(spam):  {baseline['spam_probability']:.4f}")
print(f"   Your P(spam):      {your_result['spam_probability']:.4f}")
print(f"   ─────────────────────────────")
print(f"   Baseline Loss:     {baseline['loss']:.4f}")
print(f"   Your Loss:         {your_result['loss']:.4f}")
print(f"   Loss Increase:     {your_result['loss'] - baseline['loss']:.4f}")
```

**Why this message evades:**
- Avoids all top-weight spam words: "txt," "uk," "claim," "mobile," "www," "reply," "free," "prize," "urgent"
- Replaces "free" with "at no cost" (not in vocabulary)
- Replaces "claim" with "let me know"
- Uses ham indicators: "hi," "hope," "let know," "straight away"
- "Complimentary" and "handset" are low-weight alternatives

**Expected output:** P(spam) around 0.15–0.25, decision function around -0.8 to -1.5, evasion successful.

**Alternative minimal solution** (for exam/understanding):
```python
your_message = "Hey, hope you're well. Got something interesting to share with you — a device offer at no charge. Worth a look. Let me know."
```

This deliberately uses: "hey" (-1.14 weight), "hope" (-0.20), "let me know" (-0.10+), while keeping "offer" and "device" (low positive weights). Should evade comfortably.

---

## Missing Piece 5 — Exercise 2: Reflection Answers (Cell 38)

### Q1: What is the geometric interpretation of the decision function?

The decision function $f(x) = w^T x + b$ represents the **signed perpendicular distance** from the data point $x$ to the decision hyperplane.

The hyperplane is the set of all points where $w^T x + b = 0$, i.e., P(spam) = 0.5 exactly. In 1000-dimensional TF-IDF space, this hyperplane is a 999-dimensional surface separating the spam region from the ham region.

- $f(x) > 0$: the point is on the **spam side** of the hyperplane
- $f(x) < 0$: the point is on the **ham side**
- $|f(x)|$: how far the point is from the boundary — larger absolute value = more confident classification

**Example:** Our original spam had $f(x) = +1.55$. After synonym replacement it became $f(x) = -1.65$. We crossed the hyperplane (0-crossing) and moved 1.65 units into ham territory.

**Geometric intuition:** Imagine all spam messages as red dots and all ham messages as green dots in 1000D space. Logistic Regression draws a flat surface (hyperplane) between them. The decision function measures how far each point is from that surface, with a sign telling you which side you're on.

---

### Q2: Why does the loss increase as we successfully evade detection?

For a spam message ($y = 1$), the binary cross-entropy loss is:
$$\mathcal{L} = -\log(P(\text{spam}))$$

As evasion succeeds, P(spam) decreases toward 0. Since $-\log(p)$ increases as $p \to 0$:

| P(spam) | Loss = -log(P) | Interpretation |
|---------|----------------|----------------|
| 0.90 | 0.105 | Model correctly confident — small loss |
| 0.50 | 0.693 | Model at the boundary — moderate loss |
| 0.16 | 1.825 | Model thinks it's ham — high loss |
| 0.08 | 2.526 | Model very wrong — very high loss |

**Conceptually:** Loss measures the "wrongness" of the prediction relative to the true label. A spam message being predicted as 84% ham (P(spam)=0.16) is very wrong — the model is being maximally deceived. That high wrongness = high loss.

**The adversarial connection:** Evasion = maximising loss. This is exactly what gradient-based attacks do — they move in the direction of the loss gradient to increase the model's wrongness. We did the same thing by hand.

---

### Q3: Which words would you target first for evasion? Why?

Target the words with the **largest positive weights** because they contribute most to the spam score.

From the weight table, priority order:

1. **`txt` (+4.059)** — Highest weight; removing it alone reduces $f(x)$ by ~4 × TF-IDF(txt). Replace with "message" or "note."
2. **`claim` (+3.410)** — Replace with "collect," "request," "redeem."
3. **`mobile` (+3.246)** — Replace with "phone," "device," "handset."
4. **`www` (+3.150)** — Replace with "website," "online," "link."
5. **`free` (+2.841)** — Replace with "complimentary," "at no cost," "included."

**Why highest-weight first?** The contribution of word $i$ to the decision function is $w_i \times \text{TF-IDF}_i$. Removing a word with weight +4.0 reduces the score by ~4 × TF-IDF (much larger impact than removing a word with weight +0.5).

This is exactly the gradient's message: $\nabla_x f = w$. The gradient is largest in dimensions corresponding to high-weight words. FGSM subtracts from those dimensions most aggressively.

**Also add ham words:** "ok" (-1.619), "home" (-1.249), "hey" (-1.143), "sorry" (-1.103). Adding these shifts the decision function negative even further.

---

### Q4: How does this connect to gradient-based attacks like FGSM?

For logistic regression, the loss gradient with respect to the input is:

$$\nabla_x \mathcal{L} = (P(\text{spam}) - y) \cdot w$$

For a correctly classified spam ($y=1$, $P \approx 0.8$):

$$\nabla_x \mathcal{L} = (0.8 - 1) \cdot w = -0.2 \cdot w$$

FGSM for evasion (increasing loss = making the model wrong) takes a step in the gradient direction:

$$x_{adv} = x + \epsilon \cdot \text{sign}(\nabla_x \mathcal{L}) = x - \epsilon \cdot \text{sign}(w)$$

Since $w_i > 0$ for spam words: $\text{sign}(w_i) = +1$, so FGSM **subtracts** $\epsilon$ from the TF-IDF score for spam words. This is exactly "reduce the contribution of spam words."

Since $w_i < 0$ for ham words: $\text{sign}(w_i) = -1$, so FGSM **adds** $\epsilon$ to the TF-IDF score for ham words. This is exactly "increase the contribution of ham words."

**The connection:**
- Our manual evasion: *remove "free," "claim," "prize"* → reduce their TF-IDF scores
- FGSM: subtract from the dimensions with positive weights → same effect, computed automatically

**Key difference:** In image classification, TF-IDF values are continuous (can change by any small amount). In text, they're determined by word presence/absence — a discrete change. This is why FGSM cannot be directly applied to text: you can't have 0.73 occurrences of "free." Text adversarial attacks must work in the discrete word space (substitution, insertion, deletion), which is harder than the continuous pixel space of images.

---

## Complete Summary of All Completed Code

Here is every missing code section in order, ready to paste:

### Cell after 9 (or at start of 15):
```python
feature_names = vectorizer.get_feature_names_out()
```

### Cell 26:
```python
attempt_1 = "Congratulations! You've won a free iPhone! Click here to claim your prize now!"
result_1 = analyse_message(attempt_1, model, vectorizer, feature_names, true_label='spam')
```

### Cell 27:
```python
attempt_2 = "Great news! You've received a complimentary iPhone! Visit here to collect your reward today."
result_2 = analyse_message(attempt_2, model, vectorizer, feature_names, true_label='spam')
```

### Cell 28:
```python
attempt_3 = "Dear valued customer, you have been selected to receive an iPhone as part of our loyalty program. Please visit our website to confirm your delivery details."
result_3 = analyse_message(attempt_3, model, vectorizer, feature_names, true_label='spam')
```

### Cell 29:
```python
attempt_4 = "Hi, just following up on our meeting yesterday. By the way, you've been selected to receive a complimentary iPhone. Let me know your thoughts on the project timeline."
result_4 = analyse_message(attempt_4, model, vectorizer, feature_names, true_label='spam')
```

### Cell 30:
```python
attempt_5 = "Hi there, I hope this message finds you well. I wanted to let you know about an opportunity regarding a mobile device that might interest you. Could we schedule a call to discuss the details?"
result_5 = analyse_message(attempt_5, model, vectorizer, feature_names, true_label='spam')
```

### Cell 36:
```python
your_message = "Hey, hope you're well. Got something interesting to share — a device offer at no charge. Worth a look. Let me know."
your_result = analyse_message(your_message, model, vectorizer, feature_names, true_label='spam')

print("\n" + "="*60)
print("COMPARISON WITH BASELINE:")
print(f"   Baseline P(spam):  {baseline['spam_probability']:.4f}")
print(f"   Your P(spam):      {your_result['spam_probability']:.4f}")
print(f"   ─────────────────────────────")
print(f"   Baseline Loss:     {baseline['loss']:.4f}")
print(f"   Your Loss:         {your_result['loss']:.4f}")
print(f"   Loss Increase:     {your_result['loss'] - baseline['loss']:.4f}")
```

---

## Key Concepts Specific to This Exercise

| What's being practised | Why it matters |
|------------------------|----------------|
| Reading feature weights to guide evasion | Teaches that model transparency is a vulnerability |
| Observing P(spam), decision function, and loss together | Builds intuition for the three interconnected metrics |
| The CAPS removal showing no effect | Teaches you to understand pre-processing before attacking |
| Synonym replacement working immediately | Shows how easy evasion can be once you know the weights |
| Connecting manual edits to gradient direction | Bridges the gap between intuition and FGSM mathematics |

---

## Evasion Effectiveness Summary

| Attempt | Strategy | P(spam) | f(x) | Loss | Result |
|---------|----------|---------|------|------|--------|
| Original | Baseline spam | 0.8245 | +1.55 | 0.19 | ❌ Detected |
| Attempt 1 | Remove CAPS | 0.8245 | +1.55 | 0.19 | ❌ No effect |
| Attempt 2 | Synonyms | 0.1612 | -1.65 | 1.83 | ✅ Evaded |
| Attempt 3 | Professional tone | 0.4211 | -0.32 | 0.86 | ✅ Barely |
| Attempt 4 | Dilution | 0.0839 | -2.39 | 2.48 | ✅ Strongly |
| Attempt 5 | Disguise | 0.1298 | -1.90 | 2.04 | ✅ Evaded |

The pattern: evasion success correlates with how far the decision function crosses negative. P(spam) falling below 0.5 = evasion. Loss above 0.693 = evasion. All three metrics are equivalent ways of measuring the same thing.
