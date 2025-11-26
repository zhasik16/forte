import joblib
import pandas as pd

# Загружаем сохраненные компоненты
model = joblib.load("data/models/best_fraud_model.pkl")
feature_names = joblib.load("data/models/feature_names.pkl")
label_encoders = joblib.load("data/models/label_encoders.pkl")

print("🎯 МОДЕЛЬ ИСПОЛЬЗУЕТ СЛЕДУЮЩИЕ ФИЧИ:")
print(f"Всего фич: {len(feature_names)}")
print("\nСписок фич:")
for i, feature in enumerate(feature_names, 1):
    print(f"{i:2d}. {feature}")

print("\n🔤 LABEL ENCODERS:")
for col, encoder in label_encoders.items():
    print(f"{col}: {list(encoder.classes_)}")

print(f"\n📊 МОДЕЛЬ: {type(model).__name__}")