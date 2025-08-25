
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
import tkinter as tk
from tkinter import ttk, messagebox

# Загрузка и подготовка данных
df = pd.read_csv("best_selling_switch_games (1).csv")
df = df.dropna(subset=['copies_sold', 'release_date', 'genre', 'developer'])
df['release_date'] = pd.to_datetime(df['release_date'], errors='coerce')
df['release_year'] = df['release_date'].dt.year

# Кодирование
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

# GUI
root = tk.Tk()
root.title("Прогноз продаж игры Nintendo Switch")

tk.Label(root, text="Жанр:").grid(row=0, column=0, padx=10, pady=5, sticky="w")
genre_cb = ttk.Combobox(root, values=list(label_encoders['genre'].classes_), width=40)
genre_cb.grid(row=0, column=1, padx=10, pady=5)

tk.Label(root, text="Разработчик:").grid(row=1, column=0, padx=10, pady=5, sticky="w")
developer_cb = ttk.Combobox(root, values=list(label_encoders['developer'].classes_), width=40)
developer_cb.grid(row=1, column=1, padx=10, pady=5)

tk.Label(root, text="Год выпуска:").grid(row=2, column=0, padx=10, pady=5, sticky="w")
year_entry = tk.Entry(root)
year_entry.grid(row=2, column=1, padx=10, pady=5)

def predict():
    genre = genre_cb.get()
    developer = developer_cb.get()
    try:
        year = int(year_entry.get())
    except ValueError:
        messagebox.showerror("Ошибка", "Год должен быть целым числом.")
        return

    if genre not in label_encoders['genre'].classes_:
        messagebox.showerror("Ошибка", f"Жанр '{genre}' не найден.")
        return
    if developer not in label_encoders['developer'].classes_:
        messagebox.showerror("Ошибка", f"Разработчик '{developer}' не найден.")
        return

    genre_idx = label_encoders['genre'].transform([genre])[0]
    dev_idx = label_encoders['developer'].transform([developer])[0]

    input_data = pd.DataFrame([[genre_idx, dev_idx, year]], columns=['genre', 'developer', 'release_year'])
    prediction = model.predict(input_data)[0]

    messagebox.showinfo("Результат", f"📦 Прогнозируемые продажи: {prediction:,.0f} копий")

tk.Button(root, text="Спрогнозировать", command=predict).grid(row=3, column=0, columnspan=2, pady=15)

root.mainloop()
