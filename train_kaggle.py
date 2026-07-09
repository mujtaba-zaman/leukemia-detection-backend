# Kaggle notebook se is file ko copy karke run karo, ya code cells mein paste karo.
# DATA_DIR: Kaggle → Add Data → apne dataset ka exact path (Copy filepath) se verify karo.

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================
# 1. CHECK GPU
# ==========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ==========================
# 2. DATA PATH (KAGGLE)
# ==========================
DATA_DIR = "/kaggle/input/datasets/mujtabaarif0323/leukeamia-dataset/Leukemia_Dataset"

TRAIN_DIR = os.path.join(DATA_DIR, "train")
TEST_DIR = os.path.join(DATA_DIR, "test")

# ==========================
# 3. CONFIGURATION
# ==========================
BATCH_SIZE = 16
NUM_EPOCHS = 15
LEARNING_RATE = 1e-4

# ==========================
# 4. DATA TRANSFORMS
# ==========================
transform_train = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

transform_test = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# ==========================
# 5. DATASET LOAD
# ==========================
train_dataset = datasets.ImageFolder(TRAIN_DIR, transform=transform_train)
test_dataset = datasets.ImageFolder(TEST_DIR, transform=transform_test)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=2,
)
test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2,
)

classes = train_dataset.classes
print("Classes:", classes)

# ==========================
# 6. MODEL (EFFICIENTNET)
# ==========================
model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)

num_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(num_features, len(classes))

model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# ==========================
# 7. TRAINING LOOP
# ==========================
train_losses = []
test_accuracies = []

for epoch in range(NUM_EPOCHS):
    model.train()
    running_loss = 0.0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    avg_loss = running_loss / len(train_loader)
    train_losses.append(avg_loss)

    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    test_accuracies.append(accuracy)

    print(
        f"Epoch [{epoch + 1}/{NUM_EPOCHS}] | Loss: {avg_loss:.4f} | Test Accuracy: {accuracy:.2f}%"
    )

# ==========================
# 8. MODEL EVALUATION
# ==========================
all_labels = []
all_preds = []

model.eval()

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        _, predicted = torch.max(outputs, 1)

        all_labels.extend(labels.cpu().numpy().tolist())
        all_preds.extend(predicted.cpu().numpy().tolist())

print("\nClassification Report:\n")
print(classification_report(all_labels, all_preds, target_names=classes))

# ==========================
# 9. CONFUSION MATRIX
# ==========================
cm = confusion_matrix(all_labels, all_preds)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=classes,
    yticklabels=classes,
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# ==========================
# 10. SAVE MODEL (+ class order for local predict.py)
# ==========================
out_dir = "/kaggle/working"
os.makedirs(out_dir, exist_ok=True)
torch.save(model.state_dict(), os.path.join(out_dir, "leukemia_classifier.pth"))
with open(os.path.join(out_dir, "class_names.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(classes))
print("Model saved:", os.path.join(out_dir, "leukemia_classifier.pth"))
print("Class order saved: class_names.txt (use same order in inference)")
