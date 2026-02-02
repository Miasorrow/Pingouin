import os
import json
import numpy as np
import matplotlib.pyplot as plt

import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from tqdm import tqdm

import torchvision
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from PIL import Image

#! Code claude
# ====================
# Hyperparamètres
# ====================
batch_size = 16
num_epochs = 20
learning_rate = 1e-4
image_size = 224
patience = 5  # Early stopping patience

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# ====================
# Transforms
# ====================
train_transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(0.2, 0.2, 0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                        [0.229, 0.224, 0.225])
])

val_test_transform = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                        [0.229, 0.224, 0.225])
])

# ====================
# Datasets
# ====================
train_dataset = datasets.ImageFolder("dataset4/train", transform=train_transform)
val_dataset   = datasets.ImageFolder("dataset4/val", transform=val_test_transform)
test_dataset  = datasets.ImageFolder("dataset4/test", transform=val_test_transform)

assert train_dataset.classes == val_dataset.classes == test_dataset.classes

classes = train_dataset.classes
num_classes = len(classes)

print("Classes :", classes)
print(f"Nombre d'images - Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")


#!Ce code compte combien d'images tu as par classe** dans ton dataset d'entraînement.
# Vérification de la distribution des classes
class_counts = {}
for _, label in train_dataset:
    class_name = classes[label]
    class_counts[class_name] = class_counts.get(class_name, 0) + 1

print("\nDistribution des classes (train):")
for cls, count in class_counts.items():
    print(f"  {cls}: {count} images")


# Calcul des poids pour gérer le déséquilibre
class_weights = []
for cls in classes:
    weight = len(train_dataset) / (num_classes * class_counts[cls])
    class_weights.append(weight)
    
class_weights = torch.tensor(class_weights, dtype=torch.float).to(device)
print("\nPoids des classes:", class_weights)

# 🔐 Sauvegarde des labels
with open("classes.json", "w") as f:
    json.dump(classes, f)

# ====================
# DataLoaders
# ====================
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
test_loader  = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

# ====================
# Modèle : ResNet18
# ====================
model = torchvision.models.resnet18(weights="IMAGENET1K_V1")
model.fc = nn.Linear(model.fc.in_features, num_classes)
model = model.to(device)

# Loss avec poids pour gérer le déséquilibre
criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# Learning rate scheduler (sans verbose)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='max', factor=0.5, patience=3
)

# ====================
# Tracking des métriques
# ====================
history = {
    'train_loss': [],
    'train_acc': [],
    'val_loss': [],
    'val_acc': []
}

# ====================
# Entraînement + Validation
# ====================
best_val_acc = 0.0
epochs_no_improve = 0

for epoch in range(num_epochs):
    # ---- TRAIN ----
    model.train()
    train_loss = 0.0
    train_correct = 0
    train_total = 0

    for data, targets in tqdm(train_loader, desc=f"Train {epoch+1}/{num_epochs}"):
        data, targets = data.to(device), targets.to(device)

        optimizer.zero_grad()
        outputs = model(data)
        loss = criterion(outputs, targets)
        loss.backward()
        
        # Gradient clipping pour stabiliser l'entraînement
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()

        train_loss += loss.item()
        
        _, preds = torch.max(outputs, 1)
        train_correct += (preds == targets).sum().item()
        train_total += targets.size(0)

    train_loss /= len(train_loader)
    train_acc = 100 * train_correct / train_total

    # ---- VALIDATION ----
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for data, targets in val_loader:
            data, targets = data.to(device), targets.to(device)

            outputs = model(data)
            loss = criterion(outputs, targets)
            val_loss += loss.item()

            _, preds = torch.max(outputs, 1)
            correct += (preds == targets).sum().item()
            total += targets.size(0)

    val_loss /= len(val_loader)
    val_acc = 100 * correct / total

    # Mise à jour du learning rate
    scheduler.step(val_acc)

    # Sauvegarde des métriques
    history['train_loss'].append(train_loss)
    history['train_acc'].append(train_acc)
    history['val_loss'].append(val_loss)
    history['val_acc'].append(val_acc)

    # ⭐ Sauvegarde du meilleur modèle
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        epochs_no_improve = 0
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_acc': val_acc,
        }, "best_model.pth")
        print(f"✅ Nouveau meilleur modèle sauvegardé!")
    else:
        epochs_no_improve += 1

    print(
        f"\nEpoch {epoch+1}/{num_epochs} | "
        f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
        f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%"
    )

    # Early stopping
    if epochs_no_improve >= patience:
        print(f"\n⚠️ Early stopping après {patience} epochs sans amélioration")
        break

# ====================
# Sauvegarde des métriques
# ====================
with open("training_history.json", "w") as f:
    json.dump(history, f)

# Graphiques des courbes d'entraînement
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history['train_loss'], label='Train Loss')
plt.plot(history['val_loss'], label='Val Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.title('Loss d\'entraînement et de validation')

plt.subplot(1, 2, 2)
plt.plot(history['train_acc'], label='Train Acc')
plt.plot(history['val_acc'], label='Val Acc')
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.legend()
plt.title('Accuracy d\'entraînement et de validation')

plt.tight_layout()
plt.savefig('training_curves.png', dpi=150)
print("\n📊 Graphiques sauvegardés dans 'training_curves.png'")

# ====================
# Test final
# ====================
checkpoint = torch.load("best_model.pth", map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

correct = 0
total = 0
class_correct = {cls: 0 for cls in classes}
class_total = {cls: 0 for cls in classes}

with torch.no_grad():
    for data, targets in test_loader:
        data, targets = data.to(device), targets.to(device)
        outputs = model(data)
        _, preds = torch.max(outputs, 1)

        correct += (preds == targets).sum().item()
        total += targets.size(0)
        
        # Accuracy par classe
        for i in range(len(targets)):
            label = targets[i].item()
            class_name = classes[label]
            class_total[class_name] += 1
            if preds[i] == targets[i]:
                class_correct[class_name] += 1

test_acc = 100 * correct / total
print(f"\n🎯 Accuracy TEST FINAL: {test_acc:.2f}%")

print("\n📈 Accuracy par classe:")
for cls in classes:
    if class_total[cls] > 0:
        acc = 100 * class_correct[cls] / class_total[cls]
        print(f"  {cls}: {acc:.2f}% ({class_correct[cls]}/{class_total[cls]})")