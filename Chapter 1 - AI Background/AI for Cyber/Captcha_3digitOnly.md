# 📄 File 1: `Captcha_3digitOnly.ipynb` — Line-by-Line Explanation 

## What is this whole program doing?

A CAPTCHA is that "type the letters/numbers you see" challenge on websites that proves you're a human, not a robot. This program teaches a computer (an AI) to **automatically read and solve 3-digit CAPTCHAs**. Think of it like training a student to recognise numbers written in weird fonts on a noisy background.

---

## 🔷 CELL 0 — Importing Libraries (Tools we need)

```python
import numpy as np
```
**What it does:** Imports a library called NumPy and gives it a nickname `np`.  
**Real-life analogy:** Imagine you're going to cook. Before cooking, you bring out your tools — knives, pans, etc. `import` is just bringing tools into your kitchen. NumPy is a tool that makes working with lists of numbers (like pixel values of images) very fast. Instead of doing maths on 1000 numbers one by one, NumPy does them all at once.

---

```python
import string
```
**What it does:** Imports Python's built-in `string` library.  
**Why:** This library gives us ready-made collections of characters. For example, `string.digits` gives us `['0','1','2','3','4','5','6','7','8','9']` — all digit characters. Instead of typing all 10 digits manually, we just ask `string` for them.

---

```python
import random
```
**What it does:** Imports the `random` library.  
**Why:** We need to create random CAPTCHAs — random number combinations like "394", "817", etc. The `random` library is like rolling a dice — it picks random numbers for us.

---

```python
import matplotlib.pyplot as plt
```
**What it does:** Imports Matplotlib's plotting tool, nicknamed `plt`.  
**Real-life analogy:** This is like Microsoft Paint or a graph-drawing tool. We use it to display images and graphs on screen so we can see what our CAPTCHAs look like and how well training is going.

---

```python
from PIL import Image, ImageDraw, ImageFont
```
**What it does:** From a library called `PIL` (Python Imaging Library, also called Pillow), we import three specific tools: `Image`, `ImageDraw`, and `ImageFont`.
- `Image` — creates blank images (like a blank canvas)
- `ImageDraw` — lets us draw text and lines on that canvas
- `ImageFont` — controls the font style of the text we draw

**Real-life analogy:** If PIL is a full art supply shop, we're just picking up 3 specific items: a canvas (`Image`), a pen (`ImageDraw`), and a stencil font ruler (`ImageFont`).

---

```python
import torch
```
**What it does:** Imports PyTorch — the main AI/deep learning library.  
**Real-life analogy:** If building AI is like building a house, PyTorch is the construction company. It provides all the foundational tools — bricks, cement, machinery — to build neural networks (the AI brain).

---

```python
import torch.nn as nn
```
**What it does:** Imports the "neural network" module from PyTorch, nicknamed `nn`.  
**Why:** `nn` contains ready-made building blocks for AI models — like layers of neurons, activation functions, etc. Think of `nn` as a catalogue of brain parts you can assemble.

---

```python
import torch.optim as optim
```
**What it does:** Imports the "optimiser" module, nicknamed `optim`.  
**Why:** An optimiser is what makes the AI **learn**. After the AI makes a wrong guess, the optimiser adjusts the AI's internal settings to do better next time. It's like a teacher correcting your mistakes and telling you how to improve.

---

```python
import torch.nn.functional as F
```
**What it does:** Imports functional operations from PyTorch, nicknamed `F`.  
**Why:** This contains mathematical functions like ReLU (a way of switching neurons on/off) that we apply during the AI's thinking process.

---

```python
from torch.utils.data import Dataset, DataLoader
```
**What it does:** Imports two classes: `Dataset` and `DataLoader`.
- `Dataset` — a blueprint for organising your data
- `DataLoader` — feeds data to the AI in small batches during training

**Real-life analogy:** Imagine you're feeding 30,000 flashcards to a student. You don't give them all at once — you hand them in stacks of 32 cards at a time. `DataLoader` is the person handing stacks, `Dataset` is how the flashcards are organised.

---

```python
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
```
**What it does:** From the `sklearn` (scikit-learn) library, imports tools to measure how accurate our AI is.
- `confusion_matrix` — creates a table showing which digits the AI got right/wrong
- `ConfusionMatrixDisplay` — turns that table into a visual chart

**Real-life analogy:** After a student takes a test, the teacher makes a report card. This is the report card generator.

---

## 🔷 CELL 1 — Creating Fake CAPTCHA Images

```python
NUM_SAMPLES_TRAIN = 30000
NUM_SAMPLES_VAL   = 6000
NUM_SAMPLES_TEST  = 6000
```
**What it does:** Sets how many CAPTCHA images to create.
- 30,000 for **training** — the AI studies these to learn
- 6,000 for **validation** — used to check how learning is going (like a practice test)
- 6,000 for **testing** — the final exam the AI has never seen before

**Real-life analogy:** You're preparing a student for an exam. You give them 30,000 practice questions, use 6,000 for mock tests while studying, and keep 6,000 completely unseen questions for the final exam.

---

```python
IMG_WIDTH   = 100
IMG_HEIGHT  = 50
```
**What it does:** Each CAPTCHA image will be **100 pixels wide** and **50 pixels tall**.  
**Real-life analogy:** Like deciding your photo frame size before printing a picture.

---

```python
NUM_DIGITS  = 3
```
**What it does:** Each CAPTCHA will have exactly **3 digits** (e.g., "472").

---

```python
CHARS = list(string.digits)  # ['0','1','2','3','4','5','6','7','8','9']
```
**What it does:** Creates a list of all possible characters — just the digits 0 through 9. `string.digits` gives the string `"0123456789"`, and `list()` converts it to `['0','1','2',...,'9']`.  
**Why:** We limit ourselves to digits only (not letters), keeping it simpler.

---

```python
FONT_PATH = None
FONT_SIZE = 50
```
**What it does:** `FONT_PATH = None` means we'll use the default built-in font (no special font file). `FONT_SIZE = 50` sets the text size to 50 pixels tall.

---

```python
def random_color_range(low=0, high=255):
    return (
        random.randint(low, high),
        random.randint(low, high),
        random.randint(low, high)
    )
```
**What it does:** Defines a function (a reusable mini-program) that generates a random colour.  
**How colours work:** On a computer, every colour is made of 3 values — **Red, Green, Blue** (RGB) — each between 0 and 255. Example: `(255, 0, 0)` = pure red, `(0, 255, 0)` = pure green.  
This function picks 3 random numbers between `low` and `high` to make a random colour.  
**Why:** We want each CAPTCHA to have different random background and text colours so the AI can't just memorise one specific colour scheme.

---

```python
def generate_captcha_image_and_label():
```
**What it does:** Defines a function that creates **one CAPTCHA image** along with what digits are written on it.

---

```python
    label_str = ''.join(random.choices(CHARS, k=NUM_DIGITS))
```
**What it does:** Randomly picks 3 digits and joins them into a string like `"394"`.
- `random.choices(CHARS, k=3)` picks 3 random items from `['0'...'9']` — e.g., `['3', '9', '4']`
- `''.join(...)` glues them into one string: `"394"`

**Real-life analogy:** Like rolling a 10-sided dice 3 times to generate a 3-digit code.

---

```python
    img = Image.new('RGB', (IMG_WIDTH, IMG_HEIGHT), color=random_color_range(180,255))
```
**What it does:** Creates a new blank image (100×50 pixels) with a random **light** background colour.
- `'RGB'` = Red/Green/Blue colour mode
- `random_color_range(180, 255)` picks colours between 180–255 (light colours, since high RGB values = light/white)

**Real-life analogy:** You're getting a blank piece of paper with a random light-coloured background (cream, light yellow, etc.).

---

```python
    draw = ImageDraw.Draw(img)
```
**What it does:** Creates a "drawing tool" attached to our image — like picking up a pen to write on the paper.

---

```python
    font = ImageFont.load_default()
```
**What it does:** Loads the computer's built-in default font to write digits on the image.

---

```python
    for i, ch in enumerate(label_str):
```
**What it does:** Loops through each character in the label. For `"394"`:
- When `i=0`, `ch='3'`
- When `i=1`, `ch='9'`
- When `i=2`, `ch='4'`

`enumerate` gives both the position number (`i`) and the character (`ch`) at the same time.

---

```python
        x = 5 + i * (IMG_WIDTH // NUM_DIGITS)
```
**What it does:** Calculates where to place each digit **horizontally**.
- `IMG_WIDTH // NUM_DIGITS` = 100 // 3 = 33 pixels per digit slot
- For digit 0: x = 5 + 0×33 = **5** (left side)
- For digit 1: x = 5 + 1×33 = **38** (middle)
- For digit 2: x = 5 + 2×33 = **71** (right side)

**Why:** So digits don't all pile up on each other — they're spaced out.

---

```python
        y = random.randint(0, max(0, IMG_HEIGHT - FONT_SIZE))
```
**What it does:** Randomly picks the **vertical** position of each digit. This adds variation — some digits are higher, some lower on the image.  
`max(0, ...)` makes sure the value never goes negative.

---

```python
        draw.text((x, y), ch, font=font, fill=random_color_range(0,150))
```
**What it does:** Actually draws the digit `ch` at position `(x, y)` on the image, in a random **dark** colour (0–150 = dark colours, so they're visible on the light background).

---

```python
    for _ in range(random.randint(1,5)):
        start = (random.randint(0, IMG_WIDTH//2), random.randint(0, IMG_HEIGHT))
        end   = (random.randint(0, IMG_WIDTH//2), random.randint(0, IMG_HEIGHT))
        draw.line([start, end], fill=random_color_range(0,255), width=1)
```
**What it does:** Draws 1–5 random **noise lines** across the image.  
**Why:** Real CAPTCHAs have noise/squiggles to make it harder for bots (and AI) to read. This makes the training more realistic.  
**Real-life analogy:** Like scribbling random lines across a page to make it harder to read — but we're training the AI to read through that noise.

---

```python
    return img, label_str
```
**What it does:** Returns the finished image and the correct answer (e.g., `"394"`).

---

```python
def create_dataset(num_samples):
```
**What it does:** Defines a function that creates a whole collection of CAPTCHA images.

---

```python
    X = np.zeros((num_samples, IMG_HEIGHT, IMG_WIDTH, 3), dtype=np.uint8)
```
**What it does:** Creates an empty storage container (array) for all images.
- Shape: `(30000, 50, 100, 3)` = 30,000 images, each 50×100 pixels, with 3 colour channels (RGB)
- `np.zeros` fills it with zeros (black) initially
- `dtype=np.uint8` means values from 0–255 (standard for images)

**Real-life analogy:** Like setting up 30,000 blank photo frames before filling them in.

---

```python
    y_digit1 = np.zeros((num_samples, 10), dtype=np.float32)
    y_digit2 = np.zeros((num_samples, 10), dtype=np.float32)
    y_digit3 = np.zeros((num_samples, 10), dtype=np.float32)
```
**What it does:** Creates storage for the **labels** (correct answers) for each of the 3 digit positions. Each label uses **one-hot encoding** — a list of 10 zeros with a single 1 showing which digit it is.

**Example of one-hot encoding:** If the digit is `3`, then the one-hot vector is:  
`[0, 0, 0, 1, 0, 0, 0, 0, 0, 0]`  
Position 3 is 1, everything else is 0.

**Why one-hot?** AI models work better with this format than with just the number "3".

---

```python
    for i in range(num_samples):
        img, label_str = generate_captcha_image_and_label()
        X[i] = np.array(img)
```
**What it does:** Loops through, generates each CAPTCHA image, and stores the pixel data in `X`.  
`np.array(img)` converts the PIL image into a NumPy array of numbers.

---

```python
        y_digit1[i, int(label_str[0])] = 1.0
        y_digit2[i, int(label_str[1])] = 1.0
        y_digit3[i, int(label_str[2])] = 1.0
```
**What it does:** Sets the one-hot label for each digit.  
**Example:** If `label_str = "394"`:
- `y_digit1[i, 3] = 1.0` → digit 1 is 3
- `y_digit2[i, 9] = 1.0` → digit 2 is 9
- `y_digit3[i, 4] = 1.0` → digit 3 is 4

---

```python
print("Generating training dataset...")
X_train_np, y1_train_np, y2_train_np, y3_train_np = create_dataset(NUM_SAMPLES_TRAIN)
```
**What it does:** Creates 30,000 training CAPTCHAs. The `print` just shows a status message so you know it's running.

---

```python
X_train_np = X_train_np.astype('float32') / 255.
```
**What it does:** **Normalises** the pixel values from 0–255 down to 0.0–1.0.  
**Why:** AI models train much better with small numbers (0 to 1) than large ones (0 to 255). It's like converting miles to kilometres — the scale doesn't change what the data means, but it makes calculations easier.

---

## 🔷 CELL 2 — PyTorch Dataset & DataLoader

```python
class CaptchaDataset(Dataset):
```
**What it does:** Creates a custom class (a blueprint) that tells PyTorch how to handle our CAPTCHA data. It inherits from `Dataset`, meaning it follows PyTorch's standard data structure rules.

---

```python
    def __init__(self, X, y1, y2, y3):
        self.X = X
        self.y1 = y1
        self.y2 = y2
        self.y3 = y3
```
**What it does:** The `__init__` method runs when you first create a CaptchaDataset. It stores the images and labels inside the object. `self` refers to "this particular dataset."

---

```python
    def __len__(self):
        return self.X.shape[0]
```
**What it does:** Tells PyTorch how many items are in the dataset. `self.X.shape[0]` is the first dimension — the number of images (e.g., 30,000).  
**Why:** PyTorch needs to know the size of the dataset to manage batches properly.

---

```python
    def __getitem__(self, idx):
        img = torch.tensor(np.transpose(self.X[idx], (2,0,1)), dtype=torch.float32)
```
**What it does:** Gets one image by its index `idx` and converts it.
- `self.X[idx]` gets one image — shape is `(50, 100, 3)` meaning Height × Width × Colour
- `np.transpose(..., (2,0,1))` rearranges the dimensions to `(3, 50, 100)` — Colour × Height × Width
- This is because PyTorch expects images in format **C×H×W** (channels first), while PIL gives **H×W×C**

**Real-life analogy:** Imagine a folder of papers where each sheet is (page, row, column). PyTorch wants it as (column, page, row). You're just reorganising the order.

---

```python
        d1 = torch.tensor(self.y1[idx], dtype=torch.float32)
        d2 = torch.tensor(self.y2[idx], dtype=torch.float32)
        d3 = torch.tensor(self.y3[idx], dtype=torch.float32)
        return img, d1, d2, d3
```
**What it does:** Converts the labels for each digit into PyTorch tensors and returns all 4 things together.

---

```python
train_dataset = CaptchaDataset(X_train_np, y1_train_np, y2_train_np, y3_train_np)
val_dataset   = CaptchaDataset(X_val_np,   y1_val_np,  y2_val_np,  y3_val_np)
test_dataset  = CaptchaDataset(X_test_np,  y1_test_np, y2_test_np, y3_test_np)
```
**What it does:** Creates 3 dataset objects — one each for training, validation, and testing.

---

```python
batch_size = 32
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False)
test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False)
```
**What it does:** Creates DataLoaders that feed data in **batches of 32** images at a time.
- `shuffle=True` for training — randomly mixes the order each epoch (so the AI doesn't memorise order)
- `shuffle=False` for validation/test — order doesn't matter here

**Real-life analogy:** Instead of giving a student all 30,000 flashcards in one go, you hand them 32 at a time. And you shuffle the training deck so they can't memorise the sequence.

---

## 🔷 CELL 3 — Print Dataset Sizes

```python
print("Size of train_dataset:", len(train_dataset))
```
This just confirms 30,000 training, 6,000 validation, 6,000 test images were created. A sanity check.

---

## 🔷 CELL 4 — Visualise Sample Images

```python
def show_dataset_samples(dataset, num_samples=5):
```
Defines a function to display 5 random CAPTCHA images from the dataset so we can visually check they look right.

```python
    indices = np.random.choice(len(dataset), size=num_samples, replace=False)
```
Randomly picks 5 unique indices (no repeats — `replace=False`).

```python
    fig, axes = plt.subplots(1, num_samples, figsize=(4*num_samples, 4))
```
Creates a figure with 5 side-by-side image slots. `figsize` sets the overall display size.

```python
        digit1 = torch.argmax(d1).item()
```
`argmax` finds the position of the `1` in the one-hot vector, which gives us back the actual digit number. `.item()` converts it from a PyTorch tensor to a plain Python number.

```python
        axes[i].imshow(img_np)
        axes[i].axis("off")
        axes[i].set_title(f"Label: {digit1}{digit2}{digit3}")
```
Displays the image, hides the axis ticks, and adds a title showing the 3-digit answer.

---

## 🔷 CELL 5 — The AI Brain (CNN Model)

```python
class CaptchaNet(nn.Module):
```
Creates the AI neural network. Inheriting from `nn.Module` is the standard way to build a PyTorch model.

---

```python
    def __init__(self):
        super(CaptchaNet, self).__init__()
```
Initialises the model. `super()` calls the parent class's setup first — required boilerplate.

---

```python
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
```
**What it does:** First convolutional layer.
- Takes **3** input channels (R, G, B)
- Produces **32** output "feature maps" — 32 different patterns it learns to detect
- `kernel_size=3` — uses a 3×3 pixel window to scan the image
- `padding=1` — adds a 1-pixel border so the output stays the same size as input

**Real-life analogy:** Imagine 32 different magnifying glasses, each trained to spot a different pattern in the image (edges, curves, corners). Each glass scans the image 3×3 pixels at a time.

---

```python
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
```
**What it does:** Second and third convolutional layers. Each layer learns more complex patterns.
- Layer 1: Simple patterns (edges, lines)
- Layer 2: More complex (curves, corners)
- Layer 3: Even more complex (shapes that look like digits)

The number of filters doubles each time (32 → 64 → 128) to capture richer detail.

---

```python
        self.pool = nn.MaxPool2d(2, 2)
```
**What it does:** A **pooling** layer that shrinks the image by half each time it's applied.
- Takes a 2×2 block of pixels and keeps only the **maximum** value
- Reduces image size: 100×50 → 50×25 → 25×12 → 12×6

**Why:** Reduces computation and forces the model to focus on the strongest features, ignoring minor noise.

**Real-life analogy:** Imagine you have a detailed map and you "zoom out" — you keep the important landmarks but lose tiny irrelevant details.

---

```python
        fc_input_dim = 128 * (IMG_HEIGHT // 8) * (IMG_WIDTH // 8)
        self.fc1 = nn.Linear(fc_input_dim, 256)
```
**What it does:** After 3 pooling operations, the image is 1/8th of its original size. So:
- Height: 50 // 8 = 6
- Width: 100 // 8 = 12
- Total features: 128 × 6 × 12 = **9,216**

`nn.Linear` is a fully-connected layer that takes all 9,216 features and outputs **256** values (a compressed summary).

**Real-life analogy:** After analysing every pixel of the image, you summarise your findings in 256 key observations.

---

```python
        self.digit1 = nn.Linear(256, 10)
        self.digit2 = nn.Linear(256, 10)
        self.digit3 = nn.Linear(256, 10)
```
**What it does:** Three separate "heads" — one for each digit position. Each takes the 256 summary values and outputs **10 scores** (one per digit 0–9).  
**Why 3 heads?** Each digit is predicted independently. The highest score among the 10 tells us which digit was recognised.

---

```python
    def forward(self, x):
```
Defines the **forward pass** — what happens when an image goes through the model.

```python
        x = F.relu(self.conv1(x))
        x = self.pool(x)
```
Apply first convolution, then ReLU activation (turns negative values to 0 — keeps only positive signals), then pool (shrink by half).

```python
        x = x.view(x.size(0), -1)  # Flatten
```
After 3 convolution+pool cycles, reshapes the 3D feature map into a 1D list. Like unfolding a 3D cube into a flat line.  
`x.size(0)` = batch size, `-1` = auto-calculate the rest.

```python
        out1 = self.digit1(x)
        out2 = self.digit2(x)
        out3 = self.digit3(x)
        return out1, out2, out3
```
Passes the compressed features through all 3 heads independently, then returns 3 sets of 10 scores.

---

```python
device = torch.device("mps" if torch.cuda.is_available() else "cpu")
```
Checks if a GPU is available (for faster training). If not, uses the CPU. On most machines this defaults to `"cpu"`.

```python
model = CaptchaNet().to(device)
```
Creates the model and moves it to whichever device (CPU/GPU) is being used.

---

```python
criterion = nn.CrossEntropyLoss()
```
**What it does:** Defines the **loss function** — how we measure how wrong the AI's guess was.  
**Real-life analogy:** Like a marking scheme. If the AI guesses digit 7 but the answer is 3, the loss is high. If it guesses correctly, the loss is low. The goal of training is to minimise this loss.

```python
optimizer = optim.Adam(model.parameters(), lr=0.001)
```
**What it does:** Creates the **Adam optimiser** with a **learning rate** of 0.001.
- `model.parameters()` gives all the adjustable numbers (weights) inside the model
- `lr=0.001` controls how big each adjustment step is

**Real-life analogy:** After each wrong answer, the optimiser is the teacher who says "adjust your thinking by this much." A small learning rate = tiny careful adjustments. Too large = overshooting.

---

## 🔷 CELL 6 — Training and Validation Functions

```python
def train_one_epoch(model, dataloader, optimizer, device):
    model.train()
```
`model.train()` puts the model in **training mode** — enables certain behaviours like dropout (random neuron switching) that only apply during training.

```python
    running_loss = 0.0
    for images, y1, y2, y3 in dataloader:
```
Loops through all batches of 32 images. Each loop iteration gives one batch.

```python
        optimizer.zero_grad()
```
**Critical step:** Clears the old gradients (adjustment signals) before calculating new ones. Without this, gradients would pile up incorrectly from previous batches.  
**Real-life analogy:** Erasing the whiteboard before writing the new lesson.

```python
        out1, out2, out3 = model(images)
```
Passes the batch of images through the model — gets 3 sets of predictions (one per digit).

```python
        target1 = torch.argmax(y1, dim=1)
```
Converts one-hot labels back to class numbers (e.g., `[0,0,0,1,0,0,0,0,0,0]` → `3`). `CrossEntropyLoss` needs number format, not one-hot.

```python
        loss1 = criterion(out1, target1)
        loss2 = criterion(out2, target2)
        loss3 = criterion(out3, target3)
        loss = loss1 + loss2 + loss3
```
Calculates how wrong the AI was for each digit, then adds them together for a total loss.

```python
        loss.backward()
```
**Backpropagation** — the most important step in AI learning. This calculates how much each weight in the model contributed to the error, working backwards through the network.  
**Real-life analogy:** Tracing back through your working on an exam to find where you went wrong.

```python
        optimizer.step()
```
Updates all weights based on the gradients calculated by `.backward()`. This is where actual learning happens.

---

```python
def evaluate(model, dataloader, device):
    model.eval()
    with torch.no_grad():
```
`model.eval()` switches to evaluation mode (no dropout).  
`torch.no_grad()` stops calculating gradients — we're just measuring performance, not learning, so we save memory and computation.

---

## 🔷 CELL 7 — Run Training for 10 Epochs

```python
num_epochs = 10
```
**What is an epoch?** One full pass through all 30,000 training images. 10 epochs = the AI studies all images 10 times total.

```python
for epoch in range(num_epochs):
    train_loss = train_one_epoch(model, train_loader, optimizer, device)
    val_loss = evaluate(model, val_loader, device)
```
Each epoch: train on all training batches, then evaluate on validation set.

The output shows loss dropping over time:
- Epoch 1: Train Loss = 1.21 (high — just started learning)
- Epoch 10: Train Loss = 0.013 (very low — nearly perfect)

This means the AI is getting better with each pass through the data!

---

## 🔷 CELL 8 — Plot Training Progress

```python
plt.plot(range(1, num_epochs+1), train_losses, label='Train Loss')
plt.plot(range(1, num_epochs+1), val_losses, label='Val Loss')
```
Draws a graph showing how both training and validation loss decreased over 10 epochs. Ideally both lines go down together — meaning the AI is genuinely learning, not just memorising.

---

## 🔷 CELL 9 — Test Accuracy + Confusion Matrix

```python
model.eval()
with torch.no_grad():
    for images, y1, y2, y3 in test_loader:
        ...
        pred1 = torch.argmax(out1, dim=1)
```
Runs the model on the **unseen test set**. `argmax` picks the digit with the highest score as the prediction.

```python
all_correct = (all_pred1 == all_true1) & (all_pred2 == all_true2) & (all_pred3 == all_true3)
exact_match_acc = np.mean(all_correct)
```
**Exact match accuracy** — all 3 digits must be correct for a CAPTCHA to count as solved. The `&` means all three conditions must be true simultaneously.

```python
cm = confusion_matrix(trues, preds, labels=range(10))
disp = ConfusionMatrixDisplay(cm, display_labels=range(10))
disp.plot(values_format='d')
```
Creates a 10×10 confusion matrix for each digit:
- Rows = true digit, Columns = predicted digit
- Diagonal = correct predictions
- Off-diagonal = mistakes (e.g., confused a 7 for a 1)

---

## 🔷 CELL 10 — Check Device

```python
print(device)  # Output: cpu
```
Confirms the model trained on CPU (no GPU was available).

---

## 🎯 Summary of What the Whole File Does

| Step | What Happens |
|------|-------------|
| 1 | Generate 42,000 synthetic CAPTCHA images with random digits, colours, and noise |
| 2 | Organise them into PyTorch Datasets and DataLoaders |
| 3 | Build a CNN (Convolutional Neural Network) with 3 digit-prediction heads |
| 4 | Train the AI for 10 epochs, minimising prediction error |
| 5 | Evaluate on unseen test images, showing exact-match accuracy and confusion matrices |

**Real-world use case:** Security systems, automated web testing, accessibility tools that need to solve CAPTCHAs programmatically.
