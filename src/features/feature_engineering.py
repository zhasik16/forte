import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

def create_time_features(df):
    """Создает временные фичи из транзакций"""
    df = df.copy()
    df['transaction_hour'] = df['transdatetime'].dt.hour
    df['transaction_day'] = df['transdatetime'].dt.day
    df['transaction_dayofweek'] = df['transdatetime'].dt.dayofweek
    df['is_weekend'] = df['transaction_dayofweek'].isin([5, 6]).astype(int)
    df['is_night'] = ((df['transaction_hour'] >= 22) | (df['transaction_hour'] <= 6)).astype(int)
    return df

def create_behavioral_features(df):
    """Дополнительные поведенческие фичи"""
    df = df.copy()
    
    # Аномальная активность
    df['high_login_burstiness'] = (df['burstiness_login_interval'] > 2).astype(int)
    df['frequent_device_changes'] = (df['monthly_os_changes'] > 3).astype(int)
    
    # Отношения активностей
    df['login_activity_ratio'] = df['logins_last_7_days'] / (df['logins_last_30_days'] + 1)
    df['recent_activity_intensity'] = df['login_frequency_7d'] / (df['login_frequency_30d'] + 1)
    
    return df

def create_transaction_features(df):
    """Фичи на основе истории транзакций"""
    df = df.copy()
    
    # Для каждого клиента считаем статистики
    client_stats = df.groupby('cst_dim_id').agg({
        'amount': ['mean', 'std', 'min', 'max'],
        'transdatetime': 'count'
    }).round(2)
    
    client_stats.columns = ['amount_mean', 'amount_std', 'amount_min', 'amount_max', 'transaction_count']
    client_stats = client_stats.reset_index()
    
    # Объединяем обратно
    df = df.merge(client_stats, on='cst_dim_id', how='left')
    
    # Аномальность текущей транзакции
    df['amount_zscore'] = (df['amount'] - df['amount_mean']) / (df['amount_std'] + 1e-6)
    df['is_amount_anomaly'] = (df['amount_zscore'].abs() > 2).astype(int)
    
    return df

def encode_categorical_features(df):
    """Кодируем категориальные переменные"""
    df = df.copy()
    
    le = LabelEncoder()
    if 'direction' in df.columns:
        df['direction_encoded'] = le.fit_transform(df['direction'].astype(str))
    
    if 'last_phone_model_categorical' in df.columns:
        df['phone_model_encoded'] = le.fit_transform(df['last_phone_model_categorical'].astype(str))
    
    return df

def create_all_features(df):
    """Главная функция - создает все фичи"""
    print("Создаем временные фичи...")
    df = create_time_features(df)
    
    print("Создаем поведенческие фичи...")
    df = create_behavioral_features(df)
    
    print("Создаем транзакционные фичи...")
    df = create_transaction_features(df)
    
    print("Кодируем категориальные переменные...")
    df = encode_categorical_features(df)
    
    print(f"Итоговый размер датасета: {df.shape}")
    return df