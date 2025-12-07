import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

print("Membaca dataset...")
df = pd.read_csv('healthcare-dataset-stroke-data.csv')
print(f"Total data: {len(df)} baris")
print(f"Kolom: {df.columns.tolist()}")

print("\nCek missing values:")
print(df.isnull().sum())

print("\nDistribusi stroke:")
print(df['stroke'].value_counts())

print("\nMembersihkan data...")

if 'id' in df.columns:
    df.drop('id', axis=1, inplace=True)

if df['bmi'].isnull().sum() > 0:
    df['bmi'].fillna(df['bmi'].median(), inplace=True)
    print(f"BMI kosong diisi dengan median: {df['bmi'].median():.2f}")

if 'Other' in df['gender'].values:
    df = df[df['gender'] != 'Other']
    print("Gender 'Other' dihapus")

print(f"Data bersih: {len(df)} baris")

print("\nMengubah data kategori ke angka...")
label_encoders = {}
categorical_cols = ['gender', 'ever_married', 'work_type', 'Residence_type', 'smoking_status']

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le
    print(f"{col}: {dict(zip(le.classes_, range(len(le.classes_))))}")

X = df.drop('stroke', axis=1)
y = df['stroke']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nData training: {len(X_train)}")
print(f"Data testing: {len(X_test)}")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nMencoba berbagai nilai K...")
scores = {}

for k in [3, 5, 7, 9, 11]:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train_scaled, y_train)
    score = knn.score(X_test_scaled, y_test)
    scores[k] = score
    print(f"K={k} -> akurasi={score:.4f}")

best_k = max(scores, key=scores.get)
print(f"\nK terbaik: {best_k} dengan akurasi {scores[best_k]:.4f}")

knn_model = KNeighborsClassifier(n_neighbors=best_k)
knn_model.fit(X_train_scaled, y_train)

y_pred = knn_model.predict(X_test_scaled)
print(f"\nAkurasi final: {accuracy_score(y_test, y_pred):.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['No Stroke', 'Stroke']))

cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)

print("\nMenyimpan model...")
joblib.dump(knn_model, 'model_knn.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(label_encoders, 'encoder.pkl')
joblib.dump(X.columns.tolist(), 'fitur.pkl')

print("\nSelesai! File yang dibuat:")
print("- model_knn.pkl")
print("- scaler.pkl")
print("- encoder.pkl")
print("- fitur.pkl")