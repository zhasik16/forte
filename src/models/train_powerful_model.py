import pandas as pd
import numpy as np
import sys
import os

# Добавляем путь к src для импорта
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE
import lightgbm as lgb
import xgboost as xgb
import joblib

from features.feature_engineering import create_all_features

def clean_dataframe(df):
    """Очищает DataFrame от нечисловых колонок и обрабатывает пропуски"""
    df_clean = df.copy()
    
    # Удаляем проблемные колонки
    columns_to_drop = ['transdatetime', 'transdate', 'docno']
    df_clean = df_clean.drop(columns=[col for col in columns_to_drop if col in df_clean.columns])
    
    # Удаляем все строковые колонки (кроме тех что будем кодировать)
    string_columns = df_clean.select_dtypes(include=['object']).columns
    print(f"🔍 Найдены строковые колонки: {list(string_columns)}")
    
    # Оставляем только категориальные для кодирования
    categorical_to_keep = ['direction', 'last_phone_model_categorical', 'last_os_categorical']
    columns_to_drop = [col for col in string_columns if col not in categorical_to_keep]
    
    print(f"🗑️  Удаляем колонки: {columns_to_drop}")
    df_clean = df_clean.drop(columns=columns_to_drop)
    
    return df_clean

def train_powerful_model():
    """Обучает мощную модель с расширенными фичами"""
    print("🚀 ЗАПУСК ОБУЧЕНИЯ МОЩНОЙ МОДЕЛИ...")
    
    try:
        # Загружаем данные
        df = pd.read_csv("data/processed/merged_data.csv")
        print(f"📊 Загружено данных: {df.shape}")
        
        # ОЧИСТКА ДАННЫХ ПЕРЕД feature engineering
        df_clean = clean_dataframe(df)
        print(f"📊 После очистки: {df_clean.shape}")
        
        # Создаем ВСЕ новые фичи
        df_enhanced = create_all_features(df_clean)
        print(f"📊 После feature engineering: {df_enhanced.shape}")
        
        # Подготовка фич для обучения
        exclude_columns = ['target']
        feature_columns = [col for col in df_enhanced.columns if col not in exclude_columns]
        
        X = df_enhanced[feature_columns]
        y = df_enhanced['target']
        
        print(f"🎯 Фичей для обучения: {len(feature_columns)}")
        print(f"🎯 Распределение целевой переменной: {y.value_counts().to_dict()}")
        
        # Кодируем категориальные переменные ДО заполнения пропусков
        label_encoders = {}
        categorical_columns = X.select_dtypes(include=['object']).columns
        
        print(f"🔤 Кодируем категориальные колонки: {list(categorical_columns)}")
        
        for col in categorical_columns:
            le = LabelEncoder()
            # Заполняем NaN перед кодированием
            X[col] = X[col].fillna('unknown')
            X[col] = le.fit_transform(X[col].astype(str))
            label_encoders[col] = le
            print(f"   ✅ Закодирована: {col} (уникальных значений: {len(le.classes_)})")
        
        # Теперь заполняем пропуски в числовых колонках
        numeric_columns = X.select_dtypes(include=[np.number]).columns
        print(f"🔢 Заполняем пропуски в числовых колонках: {len(numeric_columns)}")
        
        for col in numeric_columns:
            if X[col].isna().any():
                median_val = X[col].median()
                X[col] = X[col].fillna(median_val)
                print(f"   ✅ Заполнены пропуски в {col}: {X[col].isna().sum()} -> 0")
        
        print(f"📊 Данные готовы: {X.shape}")
        
        # Обработка дисбаланса
        smote = SMOTE(random_state=42, sampling_strategy=0.5)
        X_resampled, y_resampled = smote.fit_resample(X, y)
        
        print(f"📊 После SMOTE: {X_resampled.shape}")
        print(f"🎯 Новое распределение: {pd.Series(y_resampled).value_counts().to_dict()}")
        
        # Разделение данных
        X_train, X_test, y_train, y_test = train_test_split(
            X_resampled, y_resampled, test_size=0.2, random_state=42, stratify=y_resampled
        )
        
        # Масштабирование
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Ансамбль моделей
        models = {
            'LightGBM': lgb.LGBMClassifier(
                n_estimators=200, 
                max_depth=8, 
                learning_rate=0.1, 
                random_state=42,
                class_weight='balanced'
            ),
            'RandomForest': RandomForestClassifier(
                n_estimators=100, 
                max_depth=10, 
                random_state=42,
                class_weight='balanced'
            )
        }
        
        best_model = None
        best_score = 0
        best_model_name = ""
        
        for name, model in models.items():
            print(f"\n🔍 Обучение {name}...")
            model.fit(X_train_scaled, y_train)
            
            # Кросс-валидация
            cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=3, scoring='roc_auc')
            y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
            test_auc = roc_auc_score(y_test, y_pred_proba)
            
            print(f"   {name} - CV AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
            print(f"   {name} - Test AUC: {test_auc:.4f}")
            
            if test_auc > best_score:
                best_score = test_auc
                best_model = model
                best_model_name = name
        
        print(f"\n🏆 Лучшая модель: {best_model_name} с AUC: {best_score:.4f}")
        
        # Анализ важности фич
        if hasattr(best_model, 'feature_importances_'):
            feature_importance = pd.DataFrame({
                'feature': feature_columns,
                'importance': best_model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            print("\n📊 Топ-15 самых важных фич:")
            for i, row in feature_importance.head(15).iterrows():
                print(f"   {i+1:2d}. {row['feature']}: {row['importance']:.4f}")
        
        # Сохраняем модель и компоненты
        os.makedirs("data/models", exist_ok=True)
        
        joblib.dump(best_model, "data/models/powerful_fraud_model.pkl")
        joblib.dump(feature_columns, "data/models/powerful_feature_names.pkl") 
        joblib.dump(scaler, "data/models/powerful_scaler.pkl")
        joblib.dump(label_encoders, "data/models/powerful_label_encoders.pkl")
        
        print("\n💾 Модель и компоненты сохранены:")
        print("   - data/models/powerful_fraud_model.pkl")
        print("   - data/models/powerful_feature_names.pkl")
        print("   - data/models/powerful_scaler.pkl")
        print("   - data/models/powerful_label_encoders.pkl")
        
        # Тестирование на явных случаях
        test_model_on_cases(best_model, scaler, label_encoders, feature_columns)
        
        return best_model, feature_columns
        
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        import traceback
        traceback.print_exc()

def test_model_on_cases(model, scaler, label_encoders, feature_columns):
    """Тестирует модель на явных случаях мошенничества"""
    print("\n🧪 ТЕСТИРОВАНИЕ НА ЯВНЫХ СЛУЧАЯХ:")
    
    # Явно мошеннический случай
    fraud_case = {
        'amount': 450000,
        'cst_dim_id': 99999,
        'monthly_os_changes': 5,
        'monthly_phone_model_changes': 4,
        'logins_last_7_days': 25,
        'logins_last_30_days': 30,
        'transaction_hour': 3,
        'is_weekend': 1,
        'is_night': 1,
        'burstiness_login_interval': 0.8,
        'freq_change_7d_vs_mean': 3.0
    }
    
    # Нормальный случай
    normal_case = {
        'amount': 15000,
        'cst_dim_id': 12345,
        'monthly_os_changes': 1,
        'monthly_phone_model_changes': 1,
        'logins_last_7_days': 7,
        'logins_last_30_days': 30,
        'transaction_hour': 14,
        'is_weekend': 0,
        'is_night': 0,
        'burstiness_login_interval': 0.1,
        'freq_change_7d_vs_mean': 0.1
    }
    
    for case_name, case_data in [("🚨 МОШЕННИЧЕСТВО", fraud_case), ("✅ НОРМАЛЬНО", normal_case)]:
        # Создаем полный набор фич
        full_case = {}
        for feature in feature_columns:
            if feature in case_data:
                full_case[feature] = case_data[feature]
            elif feature in label_encoders:
                # Для категориальных используем первое значение
                full_case[feature] = 0
            else:
                # Для остальных - 0 или среднее
                full_case[feature] = 0
        
        # Преобразуем в DataFrame
        case_df = pd.DataFrame([full_case])
        
        # Масштабируем
        case_scaled = scaler.transform(case_df)
        
        # Предсказываем
        probability = model.predict_proba(case_scaled)[0, 1]
        
        print(f"   {case_name}: {probability:.1%}")

if __name__ == "__main__":
    train_powerful_model()