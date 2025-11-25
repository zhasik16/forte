import pandas as pd
import numpy as np
from datetime import datetime
import chardet

def load_proper_csv(file_path):
    """
    Правильно загружает CSV файлы с разделителем ; и русскими заголовками
    """
    print(f"📁 Загружаем файл: {file_path}")
    
    # Определяем кодировку
    with open(file_path, 'rb') as f:
        encoding = chardet.detect(f.read())['encoding']
    
    print(f"🔤 Кодировка: {encoding}")
    
    # Читаем файл с правильными параметрами
    df = pd.read_csv(
        file_path, 
        encoding=encoding,
        delimiter=';',
        skipinitialspace=True,
        on_bad_lines='skip'
    )
    
    print(f"📊 Загружено: {df.shape} строк, {df.shape[1]} столбцов")
    print(f"📋 Столбцы: {df.columns.tolist()}")
    
    return df

def clean_column_names(df):
    """
    Очищает названия столбцов от лишних символов
    """
    df = df.copy()
    
    # Убираем лишние пробелы и символы
    df.columns = df.columns.str.strip()
    df.columns = df.columns.str.replace('\n', ' ')
    df.columns = df.columns.str.replace('"', '')
    
    # Приводим к нижнему регистру и заменяем пробелы на _
    df.columns = df.columns.str.lower().str.replace(' ', '_').str.replace('/', '_')
    
    print(f"🧹 Очищенные названия столбцов: {df.columns.tolist()}")
    return df

def load_transactions_data():
    """
    Загружает и обрабатывает транзакционные данные
    """
    print("\n🎯 ЗАГРУЗКА ТРАНЗАКЦИЙ...")
    transactions = load_proper_csv("../../data/raw/transactions.csv")
    transactions = clean_column_names(transactions)
    
    # Переименовываем столбцы для удобства
    column_mapping = {
        'уникальный_идентификатор_клиента': 'cst_dim_id',
        'дата_совершенной_транзакции': 'transdate',
        'дата_и_время_совершенной_транзакции': 'transdatetime', 
        'сумма_совершенного_перевода': 'amount',
        'уникальный_идентификатор_транзакции': 'docno',
        'зашифрованный_идентификатор_получателя_destination_транзакции': 'direction',
        'размеченные_транзакции(переводы),_где_1_-_мошенническая_операция_,_0_-_чистая': 'target'
    }
    
    # Применяем переименование только для существующих столбцов
    existing_columns = {k: v for k, v in column_mapping.items() if k in transactions.columns}
    transactions = transactions.rename(columns=existing_columns)
    
    # Конвертируем даты
    if 'transdatetime' in transactions.columns:
        transactions['transdatetime'] = pd.to_datetime(transactions['transdatetime'], errors='coerce')
    if 'transdate' in transactions.columns:
        transactions['transdate'] = pd.to_datetime(transactions['transdate'], errors='coerce')
    
    # Конвертируем числовые колонки
    if 'amount' in transactions.columns:
        transactions['amount'] = pd.to_numeric(transactions['amount'], errors='coerce')
    if 'target' in transactions.columns:
        transactions['target'] = pd.to_numeric(transactions['target'], errors='coerce')
    if 'cst_dim_id' in transactions.columns:
        transactions['cst_dim_id'] = pd.to_numeric(transactions['cst_dim_id'], errors='coerce')
    
    print(f"✅ Транзакции обработаны: {transactions.shape}")
    return transactions

def load_behavioral_data():
    """
    Загружает и обрабатывает поведенческие данные
    """
    print("\n🎯 ЗАГРУЗКА ПОВЕДЕНЧЕСКИХ ДАННЫХ...")
    behavioral = load_proper_csv("../../data/raw/behavioral.csv")
    behavioral = clean_column_names(behavioral)
    
    # Переименовываем столбцы
    column_mapping = {
        'дата_совершенной_транзакции': 'transdate',
        'уникальный_идентификатор_клиента': 'cst_dim_id',
        'количество_разных_версий_ос_(os_ver)_за_последние_30_дней_до_transdate_—_сколько_разных_ос_версий_использовал_клиент': 'monthly_os_changes',
        'количество_разных_моделей_телефона_(phone_model)_за_последние_30_дней_—_насколько_часто_клиент_"менял_устройство"_по_логам': 'monthly_phone_model_changes',
        'модель_телефона_из_самой_последней_сессии_(по_времени)_перед_transdate': 'last_phone_model_categorical',
        'версия_ос_из_самой_последней_сессии_перед_transdate': 'last_os_categorical',
        'количество_уникальных_логин-сессий_(минутных_тайм-слотов)_за_последние_7_дней_до_transdate': 'logins_last_7_days',
        'количество_уникальных_логин-сессий_за_последние_30_дней_до_transdate': 'logins_last_30_days',
        'среднее_число_логинов_в_день_за_последние_7_дней:_logins_last_7_days___7': 'login_frequency_7d',
        'среднее_число_логинов_в_день_за_последние_30_дней:_logins_last_30_days___30': 'login_frequency_30d',
        'относительное_изменение_частоты_логинов_за_7_дней_к_средней_частоте_за_30_дней:_(freq7d?freq30d)_freq30d(freq_{7d}_-_freq_{30d})___freq_{30d}(freq7d?freq30d)_freq30d_—_показывает,_стал_клиент_заходить_чаще_или_реже_недавно': 'freq_change_7d_vs_mean',
        'доля_логинов_за_7_дней_от_логинов_за_30_дней': 'logins_7d_over_30d_ratio',
        'средний_интервал_(в_секундах)_между_соседними_сессиями_за_последние_30_дней': 'avg_login_interval_30d',
        'стандартное_отклонение_интервалов_между_логинами_за_30_дней_(в_секундах),_измеряет_разброс_интервалов': 'std_login_interval_30d',
        'дисперсия_интервалов_между_логинами_за_30_дней_(в_секундах?),_ещё_одна_мера_разброса': 'var_login_interval_30d',
        'экспоненциально_взвешенное_среднее_интервалов_между_логинами_за_7_дней,_где_более_свежие_сессии_имеют_больший_вес_(коэффициент_затухания_0.3)': 'ewm_login_interval_7d',
        'показатель_“взрывности”_логинов:_(std?mean)_(std+mean)(std_-_mean)_(std_+_mean)(std?mean)_(std+mean)_для_интервалов': 'burstiness_login_interval',
        'fano-factor_интервалов:_variance___mean': 'fano_factor_login_interval',
        'z-скор_среднего_интервала_за_последние_7_дней_относительно_среднего_за_30_дней:_насколько_сильно_недавние_интервалы_отличаются_от_типичных,_в_единицах_стандартного_отклонения': 'zscore_avg_login_interval_7d'
    }
    
    # Применяем переименование только для существующих столбцов
    existing_columns = {k: v for k, v in column_mapping.items() if k in behavioral.columns}
    behavioral = behavioral.rename(columns=existing_columns)
    
    # Конвертируем даты
    if 'transdate' in behavioral.columns:
        behavioral['transdate'] = pd.to_datetime(behavioral['transdate'], errors='coerce')
    
    # Конвертируем числовые колонки
    numeric_columns = [
        'monthly_os_changes', 'monthly_phone_model_changes', 'logins_last_7_days',
        'logins_last_30_days', 'login_frequency_7d', 'login_frequency_30d', 
        'freq_change_7d_vs_mean', 'logins_7d_over_30d_ratio', 'avg_login_interval_30d',
        'std_login_interval_30d', 'var_login_interval_30d', 'ewm_login_interval_7d',
        'burstiness_login_interval', 'fano_factor_login_interval', 'zscore_avg_login_interval_7d'
    ]
    
    for col in numeric_columns:
        if col in behavioral.columns:
            behavioral[col] = pd.to_numeric(behavioral[col], errors='coerce')
    
    if 'cst_dim_id' in behavioral.columns:
        behavioral['cst_dim_id'] = pd.to_numeric(behavioral['cst_dim_id'], errors='coerce')
    
    print(f"✅ Поведенческие данные обработаны: {behavioral.shape}")
    return behavioral

def merge_datasets(transactions, behavioral):
    """
    Объединяет транзакционные и поведенческие данные с обработкой пустых дат
    """
    print("\n🔗 ОБЪЕДИНЕНИЕ ДАННЫХ...")
    
    # Проверяем и чистим даты перед объединением
    print("🧹 Проверяем качество данных...")
    
    # Проверяем транзакции
    print(f"📊 Транзакции до очистки: {transactions.shape}")
    transactions_clean = transactions.dropna(subset=['transdatetime', 'cst_dim_id']).copy()
    print(f"📊 Транзакции после очистки: {transactions_clean.shape}")
    print(f"❌ Удалено транзакций: {len(transactions) - len(transactions_clean)}")
    
    # Проверяем поведенческие данные
    print(f"📊 Поведенческие данные до очистки: {behavioral.shape}")
    behavioral_clean = behavioral.dropna(subset=['transdate', 'cst_dim_id']).copy()
    print(f"📊 Поведенческие данные после очистки: {behavioral_clean.shape}")
    print(f"❌ Удалено поведенческих записей: {len(behavioral) - len(behavioral_clean)}")
    
    # Проверяем есть ли данные для объединения
    if len(transactions_clean) == 0 or len(behavioral_clean) == 0:
        print("❌ Недостаточно данных для объединения после очистки")
        return None
    
    print(f"✅ Готовы к объединению: {len(transactions_clean)} транзакций и {len(behavioral_clean)} поведенческих записей")
    
    # Сортируем по датам для merge_asof
    transactions_sorted = transactions_clean.sort_values('transdatetime')
    behavioral_sorted = behavioral_clean.sort_values('transdate')
    
    # Объединяем по клиенту и ближайшей дате
    print("🔄 Объединяем данные...")
    merged_data = pd.merge_asof(
        transactions_sorted,
        behavioral_sorted,
        left_on='transdatetime',
        right_on='transdate',
        by='cst_dim_id',
        direction='nearest'
    )
    
    print(f"✅ Объединенный датасет: {merged_data.shape}")
    
    # Анализируем результат
    print("\n📈 АНАЛИЗ РЕЗУЛЬТАТА:")
    print(f"📊 Итоговый размер: {merged_data.shape}")
    
    if 'target' in merged_data.columns:
        target_stats = merged_data['target'].value_counts()
        print(f"🎯 Распределение целевой переменной:")
        print(f"   0 (чистые): {target_stats.get(0, 0)}")
        print(f"   1 (мошеннические): {target_stats.get(1, 0)}")
        if 1 in target_stats:
            fraud_percentage = (target_stats[1] / len(merged_data)) * 100
            print(f"   Процент мошенничества: {fraud_percentage:.2f}%")
    
    # Проверяем сколько записей получили поведенческие данные
    behavioral_cols = [col for col in behavioral_clean.columns if col not in ['transdate', 'cst_dim_id']]
    matched_behavioral = merged_data[behavioral_cols].notna().any(axis=1).sum()
    print(f"🔗 Транзакций с поведенческими данными: {matched_behavioral}/{len(merged_data)} ({matched_behavioral/len(merged_data)*100:.1f}%)")
    
    return merged_data

if __name__ == "__main__":
    print("🚀 ЗАПУСК ЗАГРУЗКИ И ОБРАБОТКИ ДАННЫХ...")
    
    try:
        # Загружаем данные
        transactions = load_transactions_data()
        behavioral = load_behavioral_data()
        
        # ДИАГНОСТИКА ДАННЫХ
        print("\n🔍 ДИАГНОСТИКА ДАННЫХ:")
        print(f"📊 Transactions NaN в transdatetime: {transactions['transdatetime'].isna().sum()}")
        print(f"📊 Transactions NaN в cst_dim_id: {transactions['cst_dim_id'].isna().sum()}")
        print(f"📊 Behavioral NaN в transdate: {behavioral['transdate'].isna().sum()}")
        print(f"📊 Behavioral NaN в cst_dim_id: {behavioral['cst_dim_id'].isna().sum()}")
        
        # Покажем примеры данных
        print("\n📋 ПРИМЕР ТРАНЗАКЦИЙ:")
        print(transactions[['cst_dim_id', 'transdatetime', 'amount', 'target']].head())
        
        print("\n📋 ПРИМЕР ПОВЕДЕНЧЕСКИХ ДАННЫХ:")
        print(behavioral[['cst_dim_id', 'transdate', 'logins_last_7_days', 'logins_last_30_days']].head())
        
        # Объединяем
        merged_data = merge_datasets(transactions, behavioral)
        
        if merged_data is not None:
            # Сохраняем результат
            merged_data.to_csv("../../data/processed/merged_data.csv", index=False)
            print(f"\n🎉 УСПЕХ! Данные сохранены в data/processed/merged_data.csv")
            
            # Сохраняем также отдельно фичи для анализа
            feature_columns = [col for col in merged_data.columns if col not in ['target', 'transdatetime', 'transdate']]
            merged_data[feature_columns].to_csv("../../data/processed/features_data.csv", index=False)
            print(f"📁 Фичи сохранены в data/processed/features_data.csv")
            
            # Покажем итоговую структуру данных
            print(f"\n📊 ИТОГОВАЯ СТРУКТУРА ДАННЫХ:")
            print(f"   Всего столбцов: {len(merged_data.columns)}")
            print(f"   Числовые столбцы: {len(merged_data.select_dtypes(include=[np.number]).columns)}")
            print(f"   Категориальные столбцы: {len(merged_data.select_dtypes(include=['object']).columns)}")
            print(f"   Дата/время столбцы: {len(merged_data.select_dtypes(include=['datetime']).columns)}")
            
        else:
            print("❌ Не удалось объединить данные")
        
    except Exception as e:
        print(f"❌ ОШИБКА: {e}")
        import traceback
        traceback.print_exc()