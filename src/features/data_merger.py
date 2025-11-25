import pandas as pd
from datetime import datetime, timedelta
import chardet

def detect_encoding(file_path):
    """Определяет кодировку файла"""
    with open(file_path, 'rb') as f:
        result = chardet.detect(f.read())
    return result['encoding']

def load_and_merge_data(transactions_path, behavioral_path):
    """
    Объединяет транзакционные и поведенческие данные
    """
    print("🔍 Определяем кодировки файлов...")
    
    # Определяем кодировки
    trans_encoding = detect_encoding(transactions_path)
    behav_encoding = detect_encoding(behavioral_path)
    
    print(f"📁 Кодировка transactions: {trans_encoding}")
    print(f"📁 Кодировка behavioral: {behav_encoding}")
    
    # Загружаем данные с правильной кодировкой
    try:
        transactions = pd.read_csv(transactions_path, encoding=trans_encoding)
        behavioral = pd.read_csv(behavioral_path, encoding=behav_encoding)
    except UnicodeDecodeError:
        # Пробуем альтернативные кодировки
        print("🔄 Пробуем альтернативные кодировки...")
        encodings_to_try = ['windows-1251', 'cp1251', 'iso-8859-1', 'latin1']
        
        for enc in encodings_to_try:
            try:
                transactions = pd.read_csv(transactions_path, encoding=enc)
                behavioral = pd.read_csv(behavioral_path, encoding=enc)
                print(f"✅ Успех с кодировкой: {enc}")
                break
            except UnicodeDecodeError:
                continue
        else:
            raise Exception("Не удалось определить кодировку файлов")
    
    print(f"📊 Transactions: {transactions.shape}")
    print(f"📊 Behavioral: {behavioral.shape}")
    print(f"📋 Столбцы transactions: {transactions.columns.tolist()}")
    print(f"📋 Столбцы behavioral: {behavioral.columns.tolist()}")
    
    # Конвертируем даты
    print("🕐 Конвертируем даты...")
    
    # Пробуем разные варианты названий столбцов с датами
    date_columns_trans = ['transdatetime', 'transdate', 'date', 'datetime']
    date_columns_behav = ['transdate', 'date', 'datetime']
    
    trans_date_col = next((col for col in date_columns_trans if col in transactions.columns), None)
    behav_date_col = next((col for col in date_columns_behav if col in behavioral.columns), None)
    
    if trans_date_col:
        transactions[trans_date_col] = pd.to_datetime(transactions[trans_date_col])
        print(f"✅ Конвертировали {trans_date_col} в transactions")
    else:
        print("❌ Не найден столбец с датой в transactions")
        print(f"   Доступные столбцы: {transactions.columns.tolist()}")
    
    if behav_date_col:
        behavioral[behav_date_col] = pd.to_datetime(behavioral[behav_date_col])
        print(f"✅ Конвертировали {behav_date_col} в behavioral")
    else:
        print("❌ Не найден столбец с датой в behavioral")
        print(f"   Доступные столбцы: {behavioral.columns.tolist()}")
    
    # Объединяем по клиенту и ближайшей дате
    print("🔗 Объединяем данные...")
    
    if trans_date_col and behav_date_col:
        merged_data = pd.merge_asof(
            transactions.sort_values(trans_date_col),
            behavioral.sort_values(behav_date_col),
            left_on=trans_date_col,
            right_on=behav_date_col,
            by='cst_dim_id',
            direction='nearest'
        )
        
        print(f"✅ Объединенный датасет: {merged_data.shape}")
        return merged_data
    else:
        print("❌ Не удалось объединить данные - проблемы с датами")
        return None

if __name__ == "__main__":
    print("🚀 Запуск объединения данных...")
    
    # Тестируем
    try:
        df = load_and_merge_data(
            "../../data/raw/transactions.csv", 
            "../../data/raw/behavioral.csv"
        )
        
        if df is not None:
            print(f"✅ Объединенный датасет: {df.shape}")
            print(f"✅ Столбцы: {df.columns.tolist()}")
            
            # Проверяем целевую переменную
            if 'target' in df.columns:
                print(f"✅ Целевая переменная:\n{df['target'].value_counts()}")
            else:
                print("ℹ️ Целевая переменная 'target' не найдена")
            
            # Сохраняем объединенные данные
            df.to_csv("../../data/processed/merged_data.csv", index=False)
            print("✅ Данные сохранены в ../../data/processed/merged_data.csv")
        else:
            print("❌ Не удалось объединить данные")
        
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        print("💡 Убедись, что файлы transactions.csv и behavioral.csv в папке data/raw/")
        
        # Показываем что есть в папке
        import os
        print(f"📁 Содержимое data/raw/: {os.listdir('../../data/raw')}")