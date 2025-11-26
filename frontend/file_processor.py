import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import datetime
import io
import warnings
warnings.filterwarnings('ignore')

class FileProcessor:
    def __init__(self, model, scalers, label_encoders, feature_names):
        self.model = model
        self.scalers = scalers
        self.label_encoders = label_encoders
        self.feature_names = feature_names
    
    def process_uploaded_file(self, uploaded_file):
        """Обрабатывает загруженный файл любого поддерживаемого формата"""
        try:
            file_extension = uploaded_file.name.split('.')[-1].lower()
            
            # Определяем тип файла и читаем соответствующим образом
            if file_extension in ['csv', 'txt']:
                df = pd.read_csv(uploaded_file, encoding='utf-8')
                
            elif file_extension in ['xlsx', 'xls']:
                df = pd.read_excel(uploaded_file)
                
            elif file_extension == 'json':
                df = pd.read_json(uploaded_file)
                
            elif file_extension == 'parquet':
                df = pd.read_parquet(uploaded_file)
                
            elif file_extension == 'feather':
                df = pd.read_feather(uploaded_file)
                
            else:
                st.error(f"❌ Неподдерживаемый формат файла: .{file_extension}")
                return None
            
            st.success(f"✅ Файл {uploaded_file.name} загружен: {df.shape[0]} строк, {df.shape[1]} столбцов")
            
            # Показываем предпросмотр данных
            with st.expander("🔍 Предпросмотр данных"):
                st.write("**Первые 5 строк:**")
                st.dataframe(df.head())
                st.write("**Информация о данных:**")
                st.write(f"- Типы данных: {df.dtypes.to_dict()}")
                st.write(f"- Пропущенные значения: {df.isnull().sum().sum()}")
            
            # Автоматическое определение структуры
            self._analyze_file_structure(df)
            
            # Предобработка и предсказание
            results = self._predict_batch(df)
            
            return results
            
        except Exception as e:
            st.error(f"❌ Ошибка обработки файла {uploaded_file.name}: {e}")
            return None
    
    def _analyze_file_structure(self, df):
        """Анализирует структуру файла и предлагает сопоставление столбцов"""
        st.info("📋 Анализ структуры файла:")
        
        # Показываем доступные столбцы
        available_columns = df.columns.tolist()
        st.write(f"**Найдены столбцы:** {available_columns}")
        
        # Автоматическое сопоставление с нашими фичами
        column_mapping = {}
        
        for feature in self.feature_names[:10]:  # Покажем первые 10 для примера
            # Ищем похожие названия столбцов
            matching_columns = [col for col in available_columns if feature.lower() in col.lower()]
            if matching_columns:
                column_mapping[feature] = matching_columns[0]
        
        if column_mapping:
            st.write("**Автоматически сопоставлены столбцы:**")
            for feature, column in column_mapping.items():
                st.write(f"  - {feature} ← {column}")
        else:
            st.warning("⚠️ Не удалось автоматически сопоставить столбцы. Используются значения по умолчанию.")
    
    def _predict_batch(self, df):
        """Предсказание для пакета данных с обработкой различных структур"""
        try:
            # Создаем копию для результатов
            result_df = df.copy()
            
            # Подготавливаем данные для модели
            processed_data = self._prepare_features(result_df)
            
            if processed_data is not None:
                # Предсказание
                probabilities = self.model.predict_proba(processed_data)[:, 1]
                predictions = self.model.predict(processed_data)
                
                # Добавляем результаты в исходный DataFrame
                result_df['fraud_probability'] = probabilities
                result_df['is_fraud'] = predictions
                result_df['risk_level'] = result_df['fraud_probability'].apply(self._get_risk_level)
                result_df['recommendation'] = result_df['is_fraud'].apply(
                    lambda x: '🚨 БЛОКИРОВАТЬ' if x == 1 else '✅ РАЗРЕШИТЬ'
                )
                result_df['timestamp'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                
                # Статистика результатов
                self._show_prediction_stats(result_df)
                
                return result_df
            
        except Exception as e:
            st.error(f"❌ Ошибка пакетного предсказания: {e}")
            return None
    
    def _prepare_features(self, df):
        """Подготавливает фичи из загруженных данных"""
        try:
            # Создаем DataFrame с правильной структурой
            processed_df = pd.DataFrame()
            
            # Для каждой фичи пытаемся найти соответствующий столбец
            for feature in self.feature_names:
                if feature in df.columns:
                    # Если столбец есть в загруженных данных - используем его
                    processed_df[feature] = df[feature]
                else:
                    # Иначе используем значение по умолчанию
                    processed_df[feature] = self._get_default_value(feature)
            
            # Предобработка данных
            return self._preprocess_batch(processed_df)
            
        except Exception as e:
            st.error(f"❌ Ошибка подготовки фич: {e}")
            return None
    
    def _get_default_value(self, feature):
        """Возвращает разумное значение по умолчанию для фичи"""
        defaults = {
            'amount': 50000,
            'cst_dim_id': 1000,
            'logins_last_7_days': 5,
            'logins_last_30_days': 25,
            'monthly_os_changes': 1,
            'monthly_phone_model_changes': 1,
            'transaction_hour': 12,
            'is_weekend': 0,
            'is_night': 0
        }
        
        # Для категориальных фич используем первое известное значение
        for cat_feature, encoder in self.label_encoders.items():
            if feature == cat_feature and len(encoder.classes_) > 0:
                return encoder.classes_[0]
        
        return defaults.get(feature, 0)
    
    def _preprocess_batch(self, df):
        """Предобработка пакета данных"""
        try:
            df_processed = df.copy()
            
            # Кодируем категориальные переменные
            for col, encoder in self.label_encoders.items():
                if col in df_processed.columns:
                    df_processed[col] = df_processed[col].astype(str)
                    
                    # Заменяем новые значения
                    known_categories = set(encoder.classes_)
                    for i, value in enumerate(df_processed[col]):
                        if value not in known_categories:
                            df_processed.loc[i, col] = encoder.classes_[0]
                    
                    df_processed[col] = encoder.transform(df_processed[col])
            
            # Масштабируем числовые признаки
            numeric_features = df_processed.select_dtypes(include=[np.number]).columns
            if len(numeric_features) > 0 and 'standard' in self.scalers:
                df_processed[numeric_features] = self.scalers['standard'].transform(df_processed[numeric_features])
            
            return df_processed[self.feature_names]
            
        except Exception as e:
            st.error(f"❌ Ошибка предобработки: {e}")
            return None
    
    def _get_risk_level(self, probability):
        """Определяет уровень риска на основе вероятности"""
        if probability >= 0.8:
            return "🚨 КРИТИЧЕСКИЙ"
        elif probability >= 0.6:
            return "⚠️ ВЫСОКИЙ"
        elif probability >= 0.4:
            return "🟡 СРЕДНИЙ"
        elif probability >= 0.2:
            return "🔵 НИЗКИЙ"
        else:
            return "✅ МИНИМАЛЬНЫЙ"
    
    def _show_prediction_stats(self, result_df):
        """Показывает статистику предсказаний"""
        total_transactions = len(result_df)
        fraud_count = result_df['is_fraud'].sum()
        fraud_percentage = (fraud_count / total_transactions) * 100
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Всего транзакций", total_transactions)
        
        with col2:
            st.metric("Подозрительные", fraud_count, f"{fraud_percentage:.1f}%")
        
        with col3:
            high_risk = len(result_df[result_df['fraud_probability'] > 0.7])
            st.metric("Высокий риск", high_risk)
        
        with col4:
            total_amount = result_df.get('amount', pd.Series([0] * len(result_df))).sum()
            st.metric("Общая сумма", f"₸ {total_amount:,.0f}")
    
    def download_results(self, result_df):
        """Создает файл для скачивания результатов"""
        # Создаем уменьшенную версию для скачивания
        download_df = result_df[['fraud_probability', 'risk_level', 'recommendation', 'timestamp']].copy()
        
        if 'amount' in result_df.columns:
            download_df['amount'] = result_df['amount']
        
        if 'cst_dim_id' in result_df.columns:
            download_df['client_id'] = result_df['cst_dim_id']
        
        # Создаем файл в памяти
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
            download_df.to_excel(writer, sheet_name='Результаты проверки', index=False)
            
            # Полный отчет
            summary = pd.DataFrame({
                'Метрика': ['Всего транзакций', 'Подозрительные', 'Доля мошенничества', 'Время проверки'],
                'Значение': [
                    len(result_df),
                    result_df['is_fraud'].sum(),
                    f"{(result_df['is_fraud'].sum() / len(result_df)) * 100:.1f}%",
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                ]
            })
            summary.to_excel(writer, sheet_name='Статистика', index=False)
        
        output.seek(0)
        
        return output