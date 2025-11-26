import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def create_behavioral_features(df):
    """Создает поведенческие фичи на основе истории"""
    df = df.copy()
    
    # 1. ИЗМЕНЕНИЕ АКТИВНОСТИ
    if 'logins_last_7_days' in df.columns and 'logins_last_30_days' in df.columns:
        df['login_ratio_7d_30d'] = df['logins_last_7_days'] / (df['logins_last_30_days'] + 1)
        df['activity_change'] = (df['logins_last_7_days'] - df['logins_last_30_days']/4) / (df['logins_last_30_days']/4 + 1)
    
    # 2. СТАБИЛЬНОСТЬ УСТРОЙСТВА
    if 'monthly_os_changes' in df.columns and 'monthly_phone_model_changes' in df.columns:
        df['device_stability_score'] = 1 / (df['monthly_os_changes'] + df['monthly_phone_model_changes'] + 1)
        df['suspicious_device_changes'] = ((df['monthly_os_changes'] > 2) | (df['monthly_phone_model_changes'] > 2)).astype(int)
    
    # 3. ПАТТЕРНЫ ВО ВРЕМЕНИ
    if 'std_login_interval_30d' in df.columns and 'avg_login_interval_30d' in df.columns:
        df['irregular_login_pattern'] = (df['std_login_interval_30d'] / (df['avg_login_interval_30d'] + 1) > 2).astype(int)
        df['login_burstiness'] = ((df['std_login_interval_30d'] - df['avg_login_interval_30d']) / 
                                 (df['std_login_interval_30d'] + df['avg_login_interval_30d'] + 1))
    
    return df

def create_transaction_features(df):
    """Создает транзакционные фичи"""
    df = df.copy()
    
    # 1. АНОМАЛЬНОСТИ СУММ
    if 'amount' in df.columns and 'cst_dim_id' in df.columns:
        # Временные средние для демо - в реальности брать из истории
        amount_stats = df.groupby('cst_dim_id')['amount'].agg(['mean', 'std']).reset_index()
        amount_stats.columns = ['cst_dim_id', 'amount_mean', 'amount_std']
        df = df.merge(amount_stats, on='cst_dim_id', how='left')
        
        df['amount_to_avg_ratio'] = df['amount'] / (df['amount_mean'] + 1)
        df['amount_to_std_ratio'] = df['amount'] / (df['amount_std'] + 1)
        df['unusual_amount'] = (df['amount_to_std_ratio'] > 2).astype(int)
    
    # 2. ЧАСТОТА ТРАНЗАКЦИЙ  
    if 'cst_dim_id' in df.columns:
        transaction_counts = df['cst_dim_id'].value_counts().reset_index()
        transaction_counts.columns = ['cst_dim_id', 'transaction_frequency']
        df = df.merge(transaction_counts, on='cst_dim_id', how='left')
    
    # 3. ВРЕМЕННЫЕ ПАТТЕРНЫ
    if 'transaction_hour' in df.columns:
        df['hour_sin'] = np.sin(2 * np.pi * df['transaction_hour']/24)
        df['hour_cos'] = np.cos(2 * np.pi * df['transaction_hour']/24)
        df['unusual_time'] = ((df['transaction_hour'] <= 5) | (df['transaction_hour'] >= 22)).astype(int)
    
    return df

def create_network_features(df):
    """Создает сетевые фичи на основе получателей"""
    df = df.copy()
    
    # 1. ИСТОРИЯ ПОЛУЧАТЕЛЯ
    if 'direction' in df.columns:
        recipient_counts = df['direction'].value_counts().reset_index()
        recipient_counts.columns = ['direction', 'recipient_frequency']
        df = df.merge(recipient_counts, on='direction', how='left')
        
        df['is_new_recipient'] = (df['recipient_frequency'] == 1).astype(int)
    
    # 2. РИСК ПОЛУЧАТЕЛЯ (симуляция - в реальности из данных)
    if 'direction' in df.columns and 'target' in df.columns:
        recipient_risk = df.groupby('direction')['target'].mean()
        df['recipient_risk_score'] = df['direction'].map(recipient_risk).fillna(0)
    
    # 3. ПОВЕДЕНИЕ КЛИЕНТА С ПОЛУЧАТЕЛЕМ
    if 'cst_dim_id' in df.columns and 'direction' in df.columns:
        client_recipient_counts = df.groupby(['cst_dim_id', 'direction']).size().reset_index(name='transactions_to_recipient')
        df = df.merge(client_recipient_counts, on=['cst_dim_id', 'direction'], how='left')
        df['is_first_time_recipient'] = (df['transactions_to_recipient'] == 1).astype(int)
    
    return df

def create_composite_features(df):
    """Создает композитные фичи риска"""
    df = df.copy()
    
    risk_factors = []
    
    # Собираем доступные risk-факторы
    if 'unusual_amount' in df.columns:
        risk_factors.append('unusual_amount')
    if 'unusual_time' in df.columns:
        risk_factors.append('unusual_time') 
    if 'suspicious_device_changes' in df.columns:
        risk_factors.append('suspicious_device_changes')
    if 'irregular_login_pattern' in df.columns:
        risk_factors.append('irregular_login_pattern')
    if 'is_new_recipient' in df.columns:
        risk_factors.append('is_new_recipient')
    if 'is_first_time_recipient' in df.columns:
        risk_factors.append('is_first_time_recipient')
    
    if risk_factors:
        df['composite_risk_score'] = df[risk_factors].sum(axis=1) / len(risk_factors)
        
        # Взвешенный риск
        weights = {
            'unusual_amount': 0.3,
            'unusual_time': 0.1, 
            'suspicious_device_changes': 0.2,
            'irregular_login_pattern': 0.1,
            'is_new_recipient': 0.2,
            'is_first_time_recipient': 0.1
        }
        
        # Применяем только доступные веса
        available_weights = {k: v for k, v in weights.items() if k in risk_factors}
        total_weight = sum(available_weights.values())
        
        df['weighted_risk_score'] = sum(df[col] * (weight/total_weight) for col, weight in available_weights.items())
    
    return df

def create_all_features(df):
    """Главная функция - создает все фичи"""
    print("🔧 Создание расширенных фич...")
    
    df = create_behavioral_features(df)
    print("   ✅ Поведенческие фичи созданы")
    
    df = create_transaction_features(df)
    print("   ✅ Транзакционные фичи созданы")
    
    df = create_network_features(df)
    print("   ✅ Сетевые фичи созданы")
    
    df = create_composite_features(df)
    print("   ✅ Композитные фичи созданы")
    
    print(f"   📊 Итоговое количество фич: {len([col for col in df.columns if col != 'target'])}")
    
    return df