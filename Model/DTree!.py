import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, StratifiedKFold, learning_curve, ShuffleSplit, GridSearchCV
from sklearn.preprocessing import RobustScaler
from sklearn.tree import DecisionTreeClassifier, export_graphviz
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import graphviz
import pydotplus
import os

# Pastikan Graphviz bisa digunakan
os.environ["PATH"] += os.pathsep + "C:/Program Files/Graphviz/bin"

# --- 1. LOAD DATASET ---
print("Memuat dataset...")
df = pd.read_csv('Dataset_PA2.csv')

label_mapping = {'Duduk': 0, 'Berdiri': 1, 'Berjalan': 2, 'Membawa': 3, 'Melambai': 4}
df['Label'] = df['Label'].map(label_mapping)
df = df.dropna(subset=['Label'])

numeric_cols = df.select_dtypes(include=[np.number]).columns
X = df[numeric_cols].drop('Label', axis=1, errors='ignore')
y = df['Label']
X = X.dropna(axis=1, how='all')

# --- 2. SPLIT DATA ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
print("\nDistribusi kelas di y_test:")
print(y_test.value_counts())

# --- 3. IMPUTASI & SCALING ---
imputer = SimpleImputer(strategy='median')
scaler = RobustScaler()

X_train_imputed = imputer.fit_transform(X_train)
X_test_imputed = imputer.transform(X_test)

X_train_scaled = scaler.fit_transform(X_train_imputed)
X_test_scaled = scaler.transform(X_test_imputed)

# --- 4. TRAINING ---
print("\nTraining Decision Tree tanpa pipeline...")
model = DecisionTreeClassifier(random_state=42)

param_grid = {
    'max_depth': [5, 10, 15, 20, None],
    'min_samples_split': [2, 3, 4, 6],
    'min_samples_leaf': [1, 2, 3, 4, 5],
    'criterion': ['entropy'],
    'ccp_alpha': np.linspace(0, 0.1, 10)
}

grid = GridSearchCV(model, param_grid, cv=StratifiedKFold(5), scoring='accuracy', n_jobs=-1, verbose=1)
grid.fit(X_train_scaled, y_train)

best_model = grid.best_estimator_

# --- 5. EVALUASI ---
y_pred = best_model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nBest Params: {grid.best_params_}")
print(f"Akurasi : {accuracy:.4f}")

joblib.dump(best_model, 'entropy_np.pkl')
joblib.dump(imputer, 'imputer_dt.pkl')
joblib.dump(scaler, 'scaler_dt.pkl')
print("Model dan preprocessing disimpan.")

# --- 6. REPORT ---
print("\nClassification Report:")
available_classes = np.unique(y_test)
available_class_names = [list(label_mapping.keys())[i] for i in available_classes]
print(classification_report(y_test, y_pred, target_names=available_class_names, labels=available_classes))

plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=available_class_names, yticklabels=available_class_names)
plt.xlabel('Prediksi')
plt.ylabel('Aktual')
plt.title('Confusion Matrix (Decision Tree)')
plt.show()

# --- 7. LEARNING CURVE ---
def plot_learning_curve(estimator, X, y):
    cv = ShuffleSplit(n_splits=5, test_size=0.2, random_state=42)
    train_sizes, train_scores, test_scores = learning_curve(estimator, X, y, cv=cv, n_jobs=-1, train_sizes=np.linspace(0.1, 1.0, 5))
    plt.figure(figsize=(10, 6))
    plt.plot(train_sizes, np.mean(train_scores, axis=1), 'o-', color="r", label="Training Score")
    plt.plot(train_sizes, np.mean(test_scores, axis=1), 'o-', color="g", label="Cross-Validation Score")
    plt.xlabel("Training Size")
    plt.ylabel("Accuracy")
    plt.title("Learning Curve (Decision Tree)")
    plt.legend(loc="best")
    plt.show()

plot_learning_curve(best_model, X_train_scaled, y_train)

# --- 8. VISUALISASI POHON ---
dot_data = export_graphviz(
    best_model,
    out_file=None,
    filled=True,
    rounded=True,
    special_characters=True,
    feature_names=X.columns,
    class_names=available_class_names
)
graph = pydotplus.graph_from_dot_data(dot_data)
graph.write_pdf("entropy_np.pdf")
print("Decision tree disimpan sebagai 'entropy_np.pdf'")
