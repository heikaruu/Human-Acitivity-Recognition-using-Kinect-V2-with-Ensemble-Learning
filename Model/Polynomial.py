import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, StratifiedKFold, learning_curve, ShuffleSplit
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.compose import ColumnTransformer
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GridSearchCV
import joblib
from matplotlib.colors import ListedColormap
from tqdm import tqdm

# --- LOAD DATA ---
print("Memuat dataset...")
df = pd.read_csv('Dataset_PA2.csv')
label_mapping = {'Duduk': 0, 'Berdiri': 1, 'Berjalan': 2, 'Membawa': 3, 'Melambai': 4}
df['Label'] = df['Label'].map(label_mapping)
df = df.dropna(subset=['Label'])
print("Dataset berhasil dimuat ✅")

# --- PREPARING DATA ---
print("\nMemproses data...")
numeric_cols = df.select_dtypes(include=[np.number]).columns
X = df[numeric_cols].drop('Label', axis=1, errors='ignore')
y = df['Label']
X = X.dropna(axis=1, how='all')

# --- SPLIT DATA ---
print("Membagi data menjadi train dan test set...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)
print("Pembagian data selesai ✅")

# --- PREPROCESSING ---
print("\nMelakukan preprocessing data...")
imputer = SimpleImputer(strategy='median')
X_train_imputed = pd.DataFrame(imputer.fit_transform(X_train), columns=X_train.columns)
X_test_imputed = pd.DataFrame(imputer.transform(X_test), columns=X_test.columns)

preprocessor = ColumnTransformer(
    transformers=[('num', RobustScaler(), X_train_imputed.columns)])
print("Preprocessing selesai ✅")

# --- GRID SEARCH UNTUK PARAMETER POLYNOMIAL ---
print("\nMemulai proses Grid Search untuk kernel polynomial...")
param_grid_poly = {
    'C': [0.1, 1, 10, 100],
    'degree': [0, 1, 2, 3, 4, 5],          # Derajat polinomial
    'gamma': [0.1, 1, 10, 'scale', 'auto'] # Parameter gamma
}

svm_poly = SVC(kernel='poly', class_weight='balanced', random_state=42)

grid_poly = GridSearchCV(
    svm_poly,
    param_grid_poly,
    cv=StratifiedKFold(5),
    scoring='accuracy',
    n_jobs=-1,
    verbose=2
)
grid_poly.fit(X_train_imputed, y_train)
best_svm_poly = grid_poly.best_estimator_
best_params_poly = grid_poly.best_params_
print(f"Grid Search selesai! Parameter terbaik: {best_params_poly} ✅")

# --- EVALUASI MODEL ---
print("\nMengevaluasi model terbaik...")
y_pred_poly = best_svm_poly.predict(X_test_imputed)
accuracy = accuracy_score(y_test, y_pred_poly)
print(f"Akurasi: {accuracy:.4f} ✅")

# --- SIMPAN MODEL TERBAIK ---
print("\nMenyimpan model terbaik...")
joblib.dump(best_svm_poly, 'poly_PA2.pkl')
print("Model berhasil disimpan sebagai 'poly_PA2.pkl' ✅")

# --- VISUALISASI LENGKAP ---
print("\nMemulai proses visualisasi...")

# 1. Confusion Matrix
print("  ├─ Membuat Confusion Matrix...")
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred_poly)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=label_mapping.keys(),
            yticklabels=label_mapping.keys())
plt.xlabel('Prediksi')
plt.ylabel('Aktual')
plt.title('Confusion Matrix (Kernel Polynomial)')
plt.show()
print("  ├─ Confusion Matrix selesai ✅")

# 2. Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred_poly, target_names=label_mapping.keys()))

# 3. Learning Curve
def plot_learning_curve(estimator, X, y):
    print("  ├─ Membuat Learning Curve...")
    cv = ShuffleSplit(n_splits=5, test_size=0.2, random_state=42)
    train_sizes, train_scores, test_scores = learning_curve(
        estimator, X, y, cv=cv, n_jobs=-1, train_sizes=np.linspace(0.1, 1.0, 5)
    )
    plt.figure(figsize=(10, 6))
    plt.plot(train_sizes, np.mean(train_scores, axis=1), 'o-', color="r", label="Training Score")
    plt.plot(train_sizes, np.mean(test_scores, axis=1), 'o-', color="g", label="Cross-Validation Score")
    plt.xlabel("Training Size")
    plt.ylabel("Accuracy")
    plt.title("Learning Curve (Kernel Polynomial)")
    plt.legend(loc="best")
    plt.show()
    print("  ├─ Learning Curve selesai ✅")

plot_learning_curve(best_svm_poly, X_train_imputed, y_train)
'''
# 4. PCA Explained Variance
print("  ├─ Membuat PCA Explained Variance...")
plt.figure(figsize=(8, 5))
pca = PCA(n_components=0.95)
pca.fit(X_train_imputed)
plt.plot(np.cumsum(pca.explained_variance_ratio_))
plt.xlabel('Number of Components')
plt.ylabel('Cumulative Explained Variance')
plt.title('PCA Explained Variance')
plt.show()
print("  ├─ PCA Explained Variance selesai ✅")

# 5. Decision Boundary (dengan PCA 2D)
print("  └─ Membuat Decision Boundary...")
pca_vis = PCA(n_components=2, random_state=42)
X_train_pca = pca_vis.fit_transform(X_train_imputed)
X_test_pca = pca_vis.transform(X_test_imputed)

# Latih model polynomial pada data PCA 2D
best_svm_poly_pca = SVC(
    kernel='poly',
    C=best_params_poly['C'],
    degree=best_params_poly['degree'],
    gamma=best_params_poly['gamma'],
    coef0=best_params_poly['coef0'],
    class_weight='balanced',
    random_state=42
)
best_svm_poly_pca.fit(X_train_pca, y_train)

plt.figure(figsize=(12, 7))
x_min, x_max = X_train_pca[:, 0].min() - 1, X_train_pca[:, 0].max() + 1
y_min, y_max = X_train_pca[:, 1].min() - 1, X_train_pca[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.2),
                     np.arange(y_min, y_max, 0.2))

# Prediksi dengan vectorization
Z = best_svm_poly_pca.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

plt.contourf(xx, yy, Z, alpha=0.5, cmap='viridis')
scatter = plt.scatter(X_train_pca[:, 0], X_train_pca[:, 1],
                      c=y_train, cmap='viridis', edgecolor='k', s=50)
plt.title(f'Decision Boundary (Kernel Poly, Best Params: {best_params_poly})', fontsize=14)
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.colorbar(scatter, ticks=np.unique(y_train))
plt.legend(handles=scatter.legend_elements()[0], labels=label_mapping.keys(), title="Aktivitas")
plt.show()
print("  └─ Decision Boundary selesai ✅")
'''
print("Semua visualisasi telah ditampilkan! 🎉")