import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import seaborn as sns
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from tqdm import tqdm

# --- Load Dataset ---
print("Memuat dataset...")
df = pd.read_csv('Dataset_PA2.csv')

label_mapping = {'Duduk': 0, 'Berdiri': 1, 'Berjalan': 2, 'Membawa': 3, 'Melambai': 4}
df['Label'] = df['Label'].map(label_mapping)
df = df.dropna(subset=['Label'])

# --- [B] Visualisasi Distribusi Kelas ---
plt.figure(figsize=(8, 5))
sns.countplot(x='Label', data=df.replace({'Label': {v: k for k, v in label_mapping.items()}}))
plt.title('Distribusi Kelas pada Dataset')
plt.xlabel('Kelas')
plt.ylabel('Jumlah Sampel')
plt.xticks(rotation=45)
plt.show()

# --- Preparing Data ---
numeric_cols = df.select_dtypes(include=[np.number]).columns
X = df[numeric_cols].drop('Label', axis=1, errors='ignore')
y = df['Label']

# Imputasi nilai yang hilang
imputer = SimpleImputer(strategy='median')
X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

# Normalisasi data
scaler = RobustScaler()
X_scaled = scaler.fit_transform(X_imputed)

# Simpan scaler ke file
joblib.dump(scaler, "scaler.pkl")
print("Scaler telah disimpan sebagai 'scaler.pkl'")

# Split data menjadi train & test
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, stratify=y, random_state=42)

# Split data train menjadi train/validation
X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
    X_train, y_train, test_size=0.2, stratify=y_train, random_state=42)

# Konversi ke Tensor
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
X_train_tensor = torch.tensor(X_train_split, dtype=torch.float32).to(device)
X_val_tensor = torch.tensor(X_val_split, dtype=torch.float32).to(device)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
y_train_tensor = torch.tensor(y_train_split.values, dtype=torch.long).to(device)
y_val_tensor = torch.tensor(y_val_split.values, dtype=torch.long).to(device)
y_test_tensor = torch.tensor(y_test.values, dtype=torch.long).to(device)


# --- Definisi Model ANN ---
class ANNModel(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(ANNModel, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        # Ganti ReLU dengan fungsi aktivasi lain
        # self.activation = nn.ReLU()    # Contoh: ReLU
        # self.activation = nn.Sigmoid()  # Contoh: Sigmoid
        self.activation = nn.ReLU()    # Contoh: Tanh
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        x = self.fc1(x)
        x = self.activation(x)  # Gunakan fungsi aktivasi yang dipilih
        x = self.fc2(x)
        return self.softmax(x)

# --- [A] Modifikasi Training Loop untuk Learning Curve ---
hidden_layer_options = [32, 64]
best_acc = 0
best_hidden_size = None
epochs = 1000  # Jumlah epoch tetap

for hidden_size in tqdm(hidden_layer_options):
    model = ANNModel(input_size=X_train.shape[1], hidden_size=hidden_size, output_size=len(label_mapping)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # List untuk menyimpan loss dan accuracy
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []

    for epoch in tqdm(range(epochs), leave=False):
        # Training
        model.train()
        optimizer.zero_grad()
        outputs = model(X_train_tensor)
        loss = criterion(outputs, y_train_tensor)
        loss.backward()
        optimizer.step()

        # Evaluasi validasi
        model.eval()
        with torch.no_grad():
            # Training metrics
            train_pred = torch.argmax(outputs, dim=1).cpu().numpy()
            train_acc = accuracy_score(y_train_split, train_pred)

            # Validation metrics
            val_outputs = model(X_val_tensor)
            val_loss = criterion(val_outputs, y_val_tensor)
            val_pred = torch.argmax(val_outputs, dim=1).cpu().numpy()
            val_acc = accuracy_score(y_val_split, val_pred)

        # Simpan metrics
        train_losses.append(loss.item())
        val_losses.append(val_loss.item())
        train_accs.append(train_acc)
        val_accs.append(val_acc)

    # Evaluasi test set
    model.eval()
    with torch.no_grad():
        test_outputs = model(X_test_tensor)
        test_pred = torch.argmax(test_outputs, dim=1).cpu().numpy()
        test_acc = accuracy_score(y_test, test_pred)

    # Simpan model terbaik
    if test_acc > best_acc:
        best_acc = test_acc
        best_hidden_size = hidden_size
        best_model = model
        best_history = {
            'train_loss': train_losses,
            'val_loss': val_losses,
            'train_acc': train_accs,
            'val_acc': val_accs
        }

    print(f"Hidden Layer {hidden_size}: Akurasi Test = {test_acc:.4f}")

# --- [A] Plot Learning Curve ---
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(best_history['train_loss'], label='Training Loss')
plt.plot(best_history['val_loss'], label='Validation Loss')
plt.title('Loss Curve')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(best_history['train_acc'], label='Training Accuracy')
plt.plot(best_history['val_acc'], label='Validation Accuracy')
plt.title('Accuracy Curve')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.tight_layout()
plt.show()

# --- Evaluasi Model Terbaik ---
with torch.no_grad():
    y_pred_tensor = best_model(X_test_tensor)
    y_pred = torch.argmax(y_pred_tensor, dim=1).cpu().numpy()

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=label_mapping.keys(),
            yticklabels=label_mapping.keys())
plt.xlabel('Prediksi')
plt.ylabel('Aktual')
plt.title('Confusion Matrix (ANN)')
plt.show()

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=label_mapping.keys()))

# --- Visualisasi Arsitektur ANN ---
from torchsummary import summary

print("\nArsitektur ANN terbaik:")
summary(best_model, (1, X_train.shape[1]))

# Simpan model terbaik
torch.save(best_model.state_dict(), "ReLU.pth")
print("Model ANN terbaik telah disimpan sebagai 'ReLU.pth' ✅")

from torchviz import make_dot

# Contoh input tensor
sample_input = torch.randn(1, X_train.shape[1]).to(device)

# Dapatkan output model
output = best_model(sample_input)

# Buat visualisasi graph
dot = make_dot(output, params=dict(best_model.named_parameters()))
dot.render("ann_ReLU", format="png", cleanup=True)

