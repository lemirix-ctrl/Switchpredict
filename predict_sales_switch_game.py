import pandas as pd
import argparse
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder

def main():
    # Загрузка данных
    df = pd.read_csv("best_selling_switch_games (1).csv")

    # Очистка и подготовка
    df = df.dropna(subset=['copies_sold', 'release_date', 'genre', 'developer'])
    df['release_date'] = pd.to_datetime(df['release_date'], errors='coerce')
    df['release_year'] = df['release_date'].dt.year

    # Кодирование признаков
    label_encoders = {}
    for col in ['genre', 'developer']:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le

    # Обучение модели
    X = df[['genre', 'developer', 'release_year']]
    y = df['copies_sold']
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)

    # Парсинг аргументов
    parser = argparse.ArgumentParser(description="Прогноз продаж Nintendo Switch игры")
    parser.add_argument("--genre", required=True, help="Жанр игры (как в CSV)")
    parser.add_argument("--developer", required=True, help="Разработчик (как в CSV)")
    parser.add_argument("--year", type=int, required=True, help="Год выхода игры")

    args = parser.parse_args()

    # Проверка
    if args.genre not in label_encoders['genre'].classes_:
        print(f"[Ошибка] Жанр '{args.genre}' не найден.")
        print("Доступные жанры:", ", ".join(label_encoders['genre'].classes_))
        return

    if args.developer not in label_encoders['developer'].classes_:
        print(f"[Ошибка] Разработчик '{args.developer}' не найден.")
        print("Доступные разработчики:", ", ".join(label_encoders['developer'].classes_))
        return

    # Кодирование ввода
    genre_idx = label_encoders['genre'].transform([args.genre])[0]
    dev_idx = label_encoders['developer'].transform([args.developer])[0]
    year = args.year

    # Прогноз
    input_data = pd.DataFrame([[genre_idx, dev_idx, year]], columns=['genre', 'developer', 'release_year'])
    predicted_sales = model.predict(input_data)[0]

    print(f"📦 Прогнозируемые продажи: {predicted_sales:,.0f} копий")

if __name__ == "__main__":
    main()
