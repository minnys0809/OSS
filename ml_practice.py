import sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# 데이터셋 로드
data = load_breast_cancer()
X, y = data.data, data.target

# train/test split (8:2)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 기본 머신러닝 모델 학습 (나무 개수: 100개)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 예측 및 정확도 출력
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("=== [1] Random Forest 기본 모델 ===")
print(f"학습 정확도: {model.score(X_train, y_train):.4f}")
print(f"예측 정확도: {accuracy:.4f}\n")
print("< Classification Report >")
print(classification_report(y_test, y_pred))
