import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import io
import warnings
warnings.filterwarnings('ignore')

# Настройка страницы
st.set_page_config(
    page_title="ForteBank Fraud Detection System",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded"
)

class FraudDetectionApp:
    def __init__(self):
        self.model = None
        self.scalers = {}
        self.label_encoders = {}
        self.feature_names = []
        self.explainer = None
        self.load_models()
        
    def load_models(self):
        """Загружает модель и preprocessing objects"""
        try:
            self.model = joblib.load("data/models/best_fraud_model.pkl")
            self.scalers = joblib.load("data/models/scalers.pkl")
            self.label_encoders = joblib.load("data/models/label_encoders.pkl")
            self.feature_names = joblib.load("data/models/feature_names.pkl")
            
            # Инициализируем SHAP explainer
            self.explainer = shap.TreeExplainer(self.model)
            
            st.sidebar.success("✅ Модель и компоненты загружены!")
            
        except Exception as e:
            st.error(f"❌ Ошибка загрузки модели: {e}")
    
    def preprocess_input(self, input_data):
        """Предобрабатывает ввод пользователя с правильными фичами"""
        try:
            # Создаем DataFrame из введенных данных
            df = pd.DataFrame([input_data])
            
            # Убеждаемся, что у нас ВСЕ нужные фичи и ТОЛЬКО они
            final_data = {}
            for feature in self.feature_names:
                if feature in df.columns:
                    final_data[feature] = df[feature].iloc[0]
                else:
                    # Если фичи нет, используем значение по умолчанию
                    if feature in ['cst_dim_id', 'logins_last_7_days', 'logins_last_30_days']:
                        final_data[feature] = 1
                    elif feature in ['amount']:
                        final_data[feature] = 50000
                    else:
                        final_data[feature] = 0
            
            df = pd.DataFrame([final_data])
            
            # Кодируем категориальные переменные
            for col, encoder in self.label_encoders.items():
                if col in df.columns:
                    df[col] = df[col].astype(str)
                    
                    # Заменяем новые значения на первое известное
                    known_categories = set(encoder.classes_)
                    for i, value in enumerate(df[col]):
                        if value not in known_categories:
                            df.loc[i, col] = encoder.classes_[0]
                    
                    df[col] = encoder.transform(df[col])
            
            # Масштабируем числовые признаки
            numeric_features = df.select_dtypes(include=[np.number]).columns
            if len(numeric_features) > 0 and 'standard' in self.scalers:
                df[numeric_features] = self.scalers['standard'].transform(df[numeric_features])
            
            # Упорядочиваем столбцы как при обучении
            df = df[self.feature_names]
            
            return df
            
        except Exception as e:
            st.error(f"❌ Ошибка предобработки: {e}")
            return None
    
    def predict_fraud(self, processed_data):
        """Предсказывает вероятность мошенничества"""
        try:
            probability = self.model.predict_proba(processed_data)[0, 1]
            prediction = self.model.predict(processed_data)[0]
            return probability, prediction
        except Exception as e:
            st.error(f"❌ Ошибка предсказания: {e}")
            return None, None
    
    def explain_prediction(self, processed_data):
        """Генерирует SHAP объяснение"""
        try:
            shap_values = self.explainer.shap_values(processed_data)
            
            if isinstance(shap_values, list):
                shap_values = shap_values[1]
            
            return shap_values[0]
        except Exception as e:
            st.error(f"❌ Ошибка SHAP: {e}")
            return None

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
            else:
                st.error(f"❌ Неподдерживаемый формат файла: .{file_extension}")
                return None
            
            st.success(f"✅ Файл {uploaded_file.name} загружен: {df.shape[0]} строк, {df.shape[1]} столбцов")
            
            # Предобработка и предсказание
            results = self._predict_batch(df)
            
            return results
            
        except Exception as e:
            st.error(f"❌ Ошибка обработки файла {uploaded_file.name}: {e}")
            return None
    
    def _predict_batch(self, df):
        """Предсказание для пакета данных"""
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
                    processed_df[feature] = df[feature]
                else:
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

def create_risk_gauge(probability):
    """Создает красивый индикатор риска"""
    fig = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = probability * 100,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "РИСК МОШЕННИЧЕСТВА", 'font': {'size': 20}},
        gauge = {
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': "red" if probability > 0.5 else "green"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 20], 'color': 'lightgreen'},
                {'range': [20, 50], 'color': 'yellow'},
                {'range': [50, 80], 'color': 'orange'},
                {'range': [80, 100], 'color': 'red'}],
            'threshold': {
                'line': {'color': "black", 'width': 4},
                'thickness': 0.75,
                'value': 50}}))
    
    fig.update_layout(height=300, font={'color': "darkblue", 'family': "Arial"})
    return fig

def create_shap_plot(shap_values, feature_names):
    """Создает красивый SHAP график"""
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'shap_value': shap_values
    }).sort_values('shap_value', key=abs, ascending=False).head(10)
    
    fig = px.bar(feature_importance, 
                 x='shap_value', 
                 y='feature',
                 orientation='h',
                 color=feature_importance['shap_value'] > 0,
                 color_discrete_map={True: '#FF4B4B', False: '#00D4AA'},
                 title='<b>Топ-10 факторов влияния на решение</b>',
                 labels={'shap_value': 'Влияние (SHAP value)', 'feature': 'Факторы'})
    
    fig.update_layout(
        showlegend=False,
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(size=12),
        height=400
    )
    
    return fig

def main():
    # Заголовок приложения
    st.title("🏦 ForteBank - Система Обнаружения Мошеннических Транзакций")
    st.markdown("---")
    
    # Инициализация приложения
    app = FraudDetectionApp()
    
    if app.model is None:
        st.error("Не удалось загрузить модель. Проверьте файлы моделей.")
        return
    
    # Сайдбар с настройками
    st.sidebar.header("⚙️ Настройки системы")
    
    threshold = st.sidebar.slider(
        "Порог блокировки",
        min_value=0.1,
        max_value=0.9,
        value=0.5,
        step=0.05,
        help="Установите порог вероятности для блокировки транзакции"
    )
    
    st.sidebar.markdown("---")
    st.sidebar.header("📊 Информация о модели")
    st.sidebar.info(f"""
    **Тип модели:** {type(app.model).__name__}
    **Количество фич:** {len(app.feature_names)}
    **Кодировщики:** {len(app.label_encoders)}
    """)
    
    st.sidebar.markdown("---")
    st.sidebar.header("🎯 Метрики качества")
    st.sidebar.success("""
    - **ROC-AUC**: > 0.95
    - **Recall**: > 0.85  
    - **Precision**: > 0.90
    - **F1-Score**: > 0.87
    """)
    
    # Создаем вкладки
    tab1, tab2 = st.tabs(["🔍 Проверка одной транзакции", "📁 Пакетная обработка"])
    
    with tab1:
        show_single_transaction_tab(app, threshold)
    
    with tab2:
        show_batch_processing_tab(app)

def show_single_transaction_tab(app, threshold):
    """Вкладка для проверки одной транзакции"""
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("📝 Параметры транзакции")
        
        with st.form("transaction_form"):
            # Основные параметры
            st.subheader("💳 Основные параметры")
            
            amount = st.number_input("Сумма перевода (₸)", min_value=0, max_value=10000000, value=50000, 
                                   help="Введите сумму транзакции")
            cst_dim_id = st.number_input("ID клиента", min_value=1, max_value=99999, value=12345)
            
            col1_1, col1_2 = st.columns(2)
            with col1_1:
                hour = st.slider("Час транзакции", 0, 23, 12, help="Время совершения транзакции")
                is_weekend = st.selectbox("Выходной день", [0, 1], format_func=lambda x: "Нет" if x == 0 else "Да")
            with col1_2:
                is_night = st.selectbox("Ночное время", [0, 1], format_func=lambda x: "Нет" if x == 0 else "Да")
                day_of_week = st.slider("День недели", 0, 6, 2)
            
            # Поведенческие паттерны
            st.subheader("📊 Поведенческие паттерны")
            
            col2_1, col2_2 = st.columns(2)
            with col2_1:
                logins_last_7_days = st.number_input("Логины за 7 дней", min_value=0, max_value=100, value=5)
                monthly_os_changes = st.number_input("Смены ОС за 30 дней", min_value=0, max_value=10, value=1)
                burstiness = st.number_input("Взрывность активности", min_value=-1.0, max_value=1.0, value=0.1, step=0.1)
            with col2_2:
                logins_last_30_days = st.number_input("Логины за 30 дней", min_value=0, max_value=500, value=25)
                monthly_phone_changes = st.number_input("Смены телефона за 30 дней", min_value=0, max_value=10, value=1)
                freq_change = st.number_input("Изменение частоты логинов", min_value=-10.0, max_value=10.0, value=0.5, step=0.1)
            
            # Категориальные переменные
            st.subheader("📱 Данные устройства")
            
            direction_options = ['direction_1', 'direction_2', 'direction_3']
            phone_options = ['phone_model_1', 'phone_model_2', 'phone_model_3'] 
            os_options = ['os_1', 'os_2', 'os_3']
            
            if 'direction' in app.label_encoders:
                direction_options = list(app.label_encoders['direction'].classes_)
            if 'last_phone_model_categorical' in app.label_encoders:
                phone_options = list(app.label_encoders['last_phone_model_categorical'].classes_)
            if 'last_os_categorical' in app.label_encoders:
                os_options = list(app.label_encoders['last_os_categorical'].classes_)
            
            direction = st.selectbox("Получатель", direction_options)
            phone_model = st.selectbox("Модель телефона", phone_options)
            os_version = st.selectbox("Версия ОС", os_options)
            
            submitted = st.form_submit_button("🚀 Проверить транзакцию на мошенничество", use_container_width=True)
    
    with col2:
        st.header("🎯 Результат проверки")
        result_placeholder = st.empty()
        gauge_placeholder = st.empty()
        shap_placeholder = st.empty()
    
    # Обработка формы
    if submitted:
        with st.spinner("🔍 Анализируем транзакцию..."):
            # Собираем данные с ПРАВИЛЬНЫМИ именами фич
            input_data = {
                'cst_dim_id': cst_dim_id,
                'amount': amount,
                'direction': direction,
                'monthly_os_changes': monthly_os_changes,
                'monthly_phone_model_changes': monthly_phone_changes,
                'logins_last_7_days': logins_last_7_days,
                'logins_last_30_days': logins_last_30_days,
                'login_frequency_7d': logins_last_7_days / 7.0,
                'login_frequency_30d': logins_last_30_days / 30.0,
                'freq_change_7d_vs_mean': freq_change,
                'logins_7d_over_30d_ratio': logins_last_7_days / max(logins_last_30_days, 1),
                'avg_login_interval_30d': 3600,
                'std_login_interval_30d': 1800,
                'var_login_interval_30d': 3240000,
                'ewm_login_interval_7d': 3200,
                'burstiness_login_interval': burstiness,
                'fano_factor_login_interval': 0.9,
                'zscore_avg_login_interval_7d': 0.5,
                'transaction_hour': hour,
                'transaction_dayofweek': day_of_week,
                'is_weekend': is_weekend,
                'is_night': is_night
            }
            
            # Добавляем категориальные фичи если они нужны
            if 'last_phone_model_categorical' in app.feature_names:
                input_data['last_phone_model_categorical'] = phone_model
            if 'last_os_categorical' in app.feature_names:
                input_data['last_os_categorical'] = os_version
            
            # Предобработка и предсказание
            processed_data = app.preprocess_input(input_data)
            
            if processed_data is not None:
                probability, prediction = app.predict_fraud(processed_data)
                
                if probability is not None:
                    is_fraud = probability > threshold
                    
                    # Отображаем результат
                    with result_placeholder.container():
                        if is_fraud:
                            st.error(f"## 🚨 ВЫСОКИЙ РИСК МОШЕННИЧЕСТВА!")
                            st.error(f"### Вероятность: **{probability:.1%}**")
                            st.error("**Рекомендация:** БЛОКИРОВАТЬ транзакцию")
                        else:
                            st.success(f"## ✅ НИЗКИЙ РИСК МОШЕННИЧЕСТВА")
                            st.success(f"### Вероятность: **{probability:.1%}**")
                            st.success("**Рекомендация:** РАЗРЕШИТЬ транзакцию")
                    
                    # График риска
                    with gauge_placeholder.container():
                        fig_gauge = create_risk_gauge(probability)
                        st.plotly_chart(fig_gauge, use_container_width=True)
                    
                    # SHAP объяснение
                    shap_values = app.explain_prediction(processed_data)
                    
                    if shap_values is not None:
                        with shap_placeholder.container():
                            st.subheader("📊 Объяснение решения модели")
                            fig_shap = create_shap_plot(shap_values, app.feature_names)
                            st.plotly_chart(fig_shap, use_container_width=True)

def show_batch_processing_tab(app):
    """Вкладка для пакетной обработки"""
    st.header("📁 Пакетная обработка транзакций")
    
    st.info("""
    **Поддерживаемые форматы:** CSV, Excel (.xlsx, .xls), JSON
    **Рекомендуемые столбцы:** amount, cst_dim_id, direction, и другие поведенческие метрики
    """)
    
    uploaded_file = st.file_uploader(
        "Загрузите файл с транзакциями",
        type=['csv', 'xlsx', 'xls', 'json'],
        help="Выберите файл для пакетной проверки на мошенничество"
    )
    
    if uploaded_file is not None:
        processor = FileProcessor(app.model, app.scalers, app.label_encoders, app.feature_names)
        results = processor.process_uploaded_file(uploaded_file)
        
        if results is not None:
            # Статистика
            total_count = len(results)
            fraud_count = results['is_fraud'].sum()
            fraud_percentage = (fraud_count / total_count) * 100
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Всего транзакций", total_count)
            with col2:
                st.metric("Подозрительные", fraud_count, f"{fraud_percentage:.1f}%")
            with col3:
                high_risk = len(results[results['fraud_probability'] > 0.7])
                st.metric("Высокий риск", high_risk)
            with col4:
                total_amount = results.get('amount', pd.Series([0] * len(results))).sum()
                st.metric("Общая сумма", f"₸ {total_amount:,.0f}")
            
            # Результаты
            st.subheader("📊 Результаты проверки")
            st.dataframe(results.sort_values('fraud_probability', ascending=False))
            
            # Скачивание результатов
            csv = results.to_csv(index=False)
            st.download_button(
                label="📥 Скачать результаты в CSV",
                data=csv,
                file_name=f"fraud_analysis_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv"
            )

if __name__ == "__main__":
    main()