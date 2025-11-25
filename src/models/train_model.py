import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE
import lightgbm as lgb
import xgboost as xgb
import joblib
import warnings
warnings.filterwarnings('ignore')

class FraudDetectionModel:
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.label_encoders = {}
        self.feature_names = []
        self.best_model = None
        
    def analyze_data(self):
        """Анализирует структуру данных перед обработкой"""
        print("\n🔍 АНАЛИЗ СТРУКТУРЫ ДАННЫХ:")
        print(f"   Всего столбцов: {len(self.df.columns)}")
        
        # Анализ типов данных
        dtypes_count = self.df.dtypes.value_counts()
        for dtype, count in dtypes_count.items():
            print(f"   {dtype}: {count} столбцов")
        
        # Покажем примеры данных для каждого типа
        print("\n📋 ПРИМЕРЫ ДАННЫХ ПО ТИПАМ:")
        for col in self.df.columns:
            if self.df[col].dtype == 'object':
                sample_values = self.df[col].dropna().head(3).tolist()
                print(f"   {col} (object): {sample_values}")
            elif 'datetime' in str(self.df[col].dtype):
                sample_values = self.df[col].dropna().head(3).tolist()
                print(f"   {col} (datetime): {sample_values}")

    def load_data(self, data_path):
        """Загружает и подготавливает данные"""
        print("📁 Загрузка данных...")
        self.df = pd.read_csv(data_path)
        print(f"📊 Данные загружены: {self.df.shape}")
        
        # Анализ структуры данных
        self.analyze_data()
        
        # Проверяем целевую переменную
        if 'target' not in self.df.columns:
            raise ValueError("Целевая переменная 'target' не найдена в данных")
        
        # Анализ целевой переменной
        target_distribution = self.df['target'].value_counts()
        print(f"🎯 Распределение целевой переменной:")
        print(f"   Чистые операции (0): {target_distribution.get(0, 0)}")
        print(f"   Мошеннические операции (1): {target_distribution.get(1, 0)}")
        
        if 1 in target_distribution:
            fraud_percentage = (target_distribution[1] / len(self.df)) * 100
            print(f"   Процент мошенничества: {fraud_percentage:.4f}%")
        
        return self.df
    
    def preprocess_data(self):
        """Предобработка данных - ИСПРАВЛЕННАЯ ВЕРСИЯ"""
        print("\n🔧 Предобработка данных...")
        df = self.df.copy()
        
        # Удаляем ненужные столбцы (включая все датовые колонки)
        columns_to_drop = ['transdatetime', 'transdate', 'docno']
        df = df.drop(columns=[col for col in columns_to_drop if col in df.columns])
        
        # Удаляем все столбцы с типом datetime или object, которые не можем закодировать
        date_columns = []
        for col in df.columns:
            if df[col].dtype == 'object':
                # Пробуем определить, является ли столбец датой
                try:
                    pd.to_datetime(df[col].head(10), errors='raise')
                    date_columns.append(col)
                    print(f"   Обнаружен столбец с датой: {col} - удаляем")
                except:
                    # Если не дата, оставляем для кодирования
                    pass
        
        df = df.drop(columns=date_columns)
        
        # Обрабатываем категориальные переменные
        categorical_columns = ['direction', 'last_phone_model_categorical', 'last_os_categorical']
        
        for col in categorical_columns:
            if col in df.columns:
                # Проверяем, что столбец существует и не пустой
                if df[col].notna().any():
                    if col not in self.label_encoders:
                        self.label_encoders[col] = LabelEncoder()
                    # Заполняем пропуски перед кодированием
                    df[col] = df[col].fillna('unknown')
                    df[col] = self.label_encoders[col].fit_transform(df[col].astype(str))
                    print(f"   Закодирована категориальная переменная: {col}")
                else:
                    print(f"   ⚠️  Столбец {col} пустой - удаляем")
                    df = df.drop(columns=[col])
        
        # Заполняем пропущенные значения в числовых колонках
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        df[numeric_columns] = df[numeric_columns].fillna(df[numeric_columns].median())
        
        # Убеждаемся, что все данные числовые
        non_numeric_columns = df.select_dtypes(exclude=[np.number]).columns
        if len(non_numeric_columns) > 0:
            print(f"   ⚠️  Обнаружены нечисловые столбцы: {list(non_numeric_columns)} - удаляем")
            df = df.drop(columns=non_numeric_columns)
        
        # Сохраняем названия фич
        self.feature_names = [col for col in df.columns if col != 'target']
        
        print(f"   Итоговое количество фич: {len(self.feature_names)}")
        print(f"   Фичи: {self.feature_names}")
        
        return df
    
    def handle_imbalance(self, X, y):
        """Обработка дисбаланса классов с помощью SMOTE"""
        print("⚖️  Обработка дисбаланса классов...")
        
        smote = SMOTE(random_state=42, sampling_strategy=0.3)  # Увеличиваем мошенничество до 30%
        X_resampled, y_resampled = smote.fit_resample(X, y)
        
        print(f"   До SMOTE: {X.shape}, распределение: {np.bincount(y)}")
        print(f"   После SMOTE: {X_resampled.shape}, распределение: {np.bincount(y_resampled)}")
        
        return X_resampled, y_resampled
    
    def train_models(self, test_size=0.2):
        """Обучение нескольких моделей"""
        print("\n🎯 Обучение моделей...")
        
        # Подготовка данных
        df_processed = self.preprocess_data()
        X = df_processed[self.feature_names]
        y = df_processed['target']
        
        # Разделение на train/test ДО обработки дисбаланса
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # Обработка дисбаланса только в тренировочных данных
        X_train_resampled, y_train_resampled = self.handle_imbalance(X_train, y_train)
        
        # Масштабирование числовых признаков
        numeric_features = X_train_resampled.select_dtypes(include=[np.number]).columns
        self.scalers['standard'] = StandardScaler()
        X_train_resampled[numeric_features] = self.scalers['standard'].fit_transform(X_train_resampled[numeric_features])
        X_test[numeric_features] = self.scalers['standard'].transform(X_test[numeric_features])
        
        # Модели для тестирования
        models = {
            'LightGBM': lgb.LGBMClassifier(
                n_estimators=200,
                max_depth=7,
                learning_rate=0.1,
                random_state=42,
                class_weight='balanced'
            ),
            'RandomForest': RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                class_weight='balanced'
            ),
            'XGBoost': xgb.XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42,
                scale_pos_weight=len(y_train[y_train==0]) / len(y_train[y_train==1])
            ),
            'LogisticRegression': LogisticRegression(
                random_state=42,
                class_weight='balanced',
                max_iter=1000
            )
        }
        
        # Обучение и оценка моделей
        best_score = 0
        self.best_model = None
        self.best_model_name = None
        
        for name, model in models.items():
            print(f"\n🔍 Обучение {name}...")
            
            # Обучение модели
            model.fit(X_train_resampled, y_train_resampled)
            self.models[name] = model
            
            # Предсказания
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            
            # Метрики
            auc = roc_auc_score(y_test, y_pred_proba)
            f1 = f1_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred)
            recall = recall_score(y_test, y_pred)
            
            print(f"   ROC-AUC: {auc:.4f}")
            print(f"   F1-Score: {f1:.4f}")
            print(f"   Precision: {precision:.4f}")
            print(f"   Recall: {recall:.4f}")
            
            # Сохраняем лучшую модель
            if auc > best_score:
                best_score = auc
                self.best_model = model
                self.best_model_name = name
        
        print(f"\n🏆 Лучшая модель: {self.best_model_name} (ROC-AUC: {best_score:.4f})")
        
        # Детальная оценка лучшей модели
        self.evaluate_best_model(X_test, y_test)
        
        return X_test, y_test
    
    def evaluate_best_model(self, X_test, y_test):
        """Детальная оценка лучшей модели"""
        print(f"\n📊 ДЕТАЛЬНАЯ ОЦЕНКА {self.best_model_name}:")
        
        y_pred = self.best_model.predict(X_test)
        y_pred_proba = self.best_model.predict_proba(X_test)[:, 1]
        
        # Ключевые метрики
        print("🎯 Ключевые метрики:")
        print(f"   ROC-AUC: {roc_auc_score(y_test, y_pred_proba):.4f}")
        print(f"   F1-Score: {f1_score(y_test, y_pred):.4f}")
        print(f"   Precision: {precision_score(y_test, y_pred):.4f}")
        print(f"   Recall: {recall_score(y_test, y_pred):.4f}")
        
        # Матрица ошибок
        print("\n📈 Матрица ошибок:")
        cm = confusion_matrix(y_test, y_pred)
        print(f"   True Negative:  {cm[0, 0]}")
        print(f"   False Positive: {cm[0, 1]}")
        print(f"   False Negative: {cm[1, 0]}")
        print(f"   True Positive:  {cm[1, 1]}")
        
        # Отчет классификации
        print("\n📋 Отчет классификации:")
        print(classification_report(y_test, y_pred, target_names=['Чистые', 'Мошеннические']))
    
    def save_model(self, model_path="../../data/models/"):
        """Сохраняет модель и preprocessing objects"""
        import os
        os.makedirs(model_path, exist_ok=True)
        
        # Сохраняем лучшую модель
        joblib.dump(self.best_model, f"{model_path}best_fraud_model.pkl")
        
        # Сохраняем preprocessing objects
        joblib.dump(self.scalers, f"{model_path}scalers.pkl")
        joblib.dump(self.label_encoders, f"{model_path}label_encoders.pkl")
        joblib.dump(self.feature_names, f"{model_path}feature_names.pkl")
        
        print(f"💾 Модель сохранена: {model_path}best_fraud_model.pkl")
        print(f"💾 Preprocessing objects сохранены в: {model_path}")

def main():
    """Главная функция для обучения модели"""
    print("🚀 ЗАПУСК ОБУЧЕНИЯ ML-МОДЕЛИ...")
    
    try:
        # Инициализация и обучение модели
        fraud_model = FraudDetectionModel()
        
        # Загрузка данных
        fraud_model.load_data("../../data/processed/merged_data.csv")
        
        # Обучение моделей
        X_test, y_test = fraud_model.train_models()
        
        # Сохранение модели
        fraud_model.save_model()
        
        print("\n🎉 МОДЕЛЬ УСПЕШНО ОБУЧЕНА И СОХРАНЕНА!")
        
    except Exception as e:
        print(f"❌ ОШИБКА: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()