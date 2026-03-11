from datetime import date, datetime, timedelta
from pathlib import Path

import joblib
import pandas as pd
import requests
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Координати Києва за замовчуванням
DEFAULT_LATITUDE = 50.4501
DEFAULT_LONGITUDE = 30.5234

# Шляхи до файлів
DEFAULT_CSV = Path("weather_daily.csv")
MODEL_BUNDLE = Path("weather_model_bundle.joblib")

# Змінні, які беремо з архівних даних Open-Meteo
HISTORICAL_DAILY_VARS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "wind_speed_10m_max",
    "shortwave_radiation_sum",
    "sunshine_duration",
    "precipitation_sum",
    "rain_sum",
]

# Ознаки, які використовуються моделлю
MODEL_FEATURES = [
    "temperature_2m_max",
    "temperature_2m_min",
    "wind_speed_10m_max",
    "shortwave_radiation_sum",
    "sunshine_duration",
    "temp_range",
    "month",
    "day_of_year",
]

# Змінні, які беремо для прогнозу на наступний день
FORECAST_FEATURE_VARS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "wind_speed_10m_max",
    "shortwave_radiation_sum",
    "sunshine_duration",
]


def fetch_historical_daily_data(latitude: float, longitude: float, start_date: str, end_date: str) -> pd.DataFrame:
    """Отримання історичних щоденних даних з Open-Meteo."""
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "daily": ",".join(HISTORICAL_DAILY_VARS),
        "timezone": "auto",
    }

    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()

    data = response.json()
    daily = data.get("daily")

    if not daily:
        raise ValueError("Сервіс Open-Meteo не повернув щоденні історичні дані.")

    df = pd.DataFrame({"date": daily["time"]})
    for column in HISTORICAL_DAILY_VARS:
        df[column] = daily.get(column, [])

    return df


def fetch_next_day_forecast_features(latitude: float, longitude: float) -> pd.DataFrame:
    """Отримання прогнозних ознак на наступний день."""
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "daily": ",".join(FORECAST_FEATURE_VARS),
        "forecast_days": 2,
        "timezone": "auto",
    }

    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()

    data = response.json()
    daily = data.get("daily")

    if not daily:
        raise ValueError("Сервіс Open-Meteo не повернув прогнозні щоденні дані.")

    df = pd.DataFrame({"date": daily["time"]})
    for column in FORECAST_FEATURE_VARS:
        df[column] = daily.get(column, [])

    # Беремо наступний день, якщо він є
    return df.iloc[[1 if len(df) > 1 else 0]].reset_index(drop=True)


def prepare_dataset(df: pd.DataFrame):
    """Підготовка датасету для навчання."""
    work_df = df.copy()

    work_df["date"] = pd.to_datetime(work_df["date"])

    numeric_columns = [
        "temperature_2m_max",
        "temperature_2m_min",
        "wind_speed_10m_max",
        "shortwave_radiation_sum",
        "sunshine_duration",
        "precipitation_sum",
        "rain_sum",
    ]

    for col in numeric_columns:
        work_df[col] = pd.to_numeric(work_df[col], errors="coerce")

    work_df = work_df.dropna(subset=numeric_columns).copy()

    # Цільова змінна: 1 - є опади, 0 - немає
    work_df["target"] = (work_df["precipitation_sum"] > 0).astype(int)

    # Додаткові ознаки
    work_df["temp_range"] = work_df["temperature_2m_max"] - work_df["temperature_2m_min"]
    work_df["month"] = work_df["date"].dt.month
    work_df["day_of_year"] = work_df["date"].dt.dayofyear

    X = work_df[MODEL_FEATURES].copy()
    y = work_df["target"].copy()

    return X, y, work_df


def build_models():
    """Створення моделей класифікації."""
    return {
        "Логістична регресія": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
        "Випадковий ліс": RandomForestClassifier(
            n_estimators=250,
            max_depth=8,
            min_samples_split=4,
            min_samples_leaf=2,
            random_state=42,
        ),
    }


def train_and_evaluate_models(X: pd.DataFrame, y: pd.Series):
    """Навчання моделей і оцінка їх якості."""
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    models = build_models()
    rows = []
    trained = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)

        rows.append({
            "Модель": name,
            "Точність": round(float(acc), 4)
        })

        trained[name] = {
            "model": model,
            "preds": preds,
            "accuracy": acc
        }

    leaderboard = pd.DataFrame(rows).sort_values(
        "Точність",
        ascending=False
    ).reset_index(drop=True)

    best_name = leaderboard.loc[0, "Модель"]
    best_model = trained[best_name]["model"]
    best_preds = trained[best_name]["preds"]

    report_df = pd.DataFrame(
        classification_report(
            y_test,
            best_preds,
            output_dict=True,
            zero_division=0
        )
    ).transpose()

    report_df = report_df.rename(columns={
        "precision": "Точність",
        "recall": "Повнота",
        "f1-score": "F1-міра",
        "support": "Кількість"
    }).reset_index().rename(columns={"index": "Клас / показник"})

    cm = confusion_matrix(y_test, best_preds)

    return {
        "leaderboard": leaderboard,
        "best_model_name": best_name,
        "best_model": best_model,
        "report_df": report_df,
        "confusion_matrix": cm,
    }


def save_model_bundle(model) -> None:
    """Збереження навченої моделі у файл."""
    bundle = {
        "model": model,
        "feature_names": MODEL_FEATURES,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
    }
    joblib.dump(bundle, MODEL_BUNDLE)


def enrich_features_for_prediction(df: pd.DataFrame) -> pd.DataFrame:
    """Додавання похідних ознак для прогнозу."""
    work_df = df.copy()
    work_df["date"] = pd.to_datetime(work_df["date"])
    work_df["temp_range"] = work_df["temperature_2m_max"] - work_df["temperature_2m_min"]
    work_df["month"] = work_df["date"].dt.month
    work_df["day_of_year"] = work_df["date"].dt.dayofyear
    return work_df


def human_label(probability: float) -> str:
    """Повертає текстовий результат прогнозу."""
    return "Очікуються опади" if probability >= 0.5 else "Опадів не очікується"


# Налаштування сторінки
st.set_page_config(
    page_title="Прогноз опадів Open-Meteo",
    page_icon="🌧️",
    layout="wide"
)

# Заголовок і привітання
st.title("🌧️ Прогноз опадів на основі метеоданих Open-Meteo")

st.write(
    "Вітаємо у застосунку прогнозування опадів. "
    "Програма отримує щоденні погодні дані з сервісу Open-Meteo, "
    "аналізує їх за допомогою алгоритмів машинного навчання та "
    "визначає ймовірність появи опадів."
)

st.write(
    "Щоб отримати результат, спочатку завантажте CSV-файл або отримайте дані з Open-Meteo, "
    "після цього натисніть кнопку **«Навчити модель»**, "
    "а потім виконайте прогноз для вибраної дати або наступного дня."
)

# Ініціалізація session_state
if "dataset" not in st.session_state:
    st.session_state.dataset = None

if "trained" not in st.session_state:
    st.session_state.trained = None

# Бічна панель
with st.sidebar:
    st.header("Параметри запиту")

    latitude = st.number_input(
        "Широта (latitude)",
        value=DEFAULT_LATITUDE,
        format="%.4f"
    )

    longitude = st.number_input(
        "Довгота (longitude)",
        value=DEFAULT_LONGITUDE,
        format="%.4f"
    )

    start_date = st.date_input(
        "Початкова дата",
        value=date.today() - timedelta(days=120)
    )

    end_date = st.date_input(
        "Кінцева дата",
        value=date.today() - timedelta(days=1)
    )

    st.caption("За замовчуванням використано координати Києва.")

# Основні колонки
left_col, right_col = st.columns(2)

# Блок даних
with left_col:
    st.subheader("1. Дані")

    uploaded_file = st.file_uploader("Завантажте CSV-файл", type=["csv"])

    if uploaded_file is not None:
        st.session_state.dataset = pd.read_csv(uploaded_file)
        st.success("CSV-файл успішно завантажено.")

    if st.button("Отримати дані з Open-Meteo", use_container_width=True):
        try:
            if start_date > end_date:
                raise ValueError("Початкова дата не може бути пізнішою за кінцеву.")

            df = fetch_historical_daily_data(
                float(latitude),
                float(longitude),
                start_date.isoformat(),
                end_date.isoformat(),
            )

            df.to_csv(DEFAULT_CSV, index=False, encoding="utf-8")
            st.session_state.dataset = df

            st.success("Дані успішно отримано та збережено у файл weather_daily.csv.")

        except Exception as error:
            st.error(f"Помилка під час отримання даних: {error}")

    if st.session_state.dataset is None and DEFAULT_CSV.exists():
        st.session_state.dataset = pd.read_csv(DEFAULT_CSV)
        st.info("Автоматично підвантажено стартовий файл weather_daily.csv.")

    if st.session_state.dataset is not None:
        st.write("Перші рядки датасету:")
        st.dataframe(st.session_state.dataset.head(), use_container_width=True)

# Блок навчання
with right_col:
    st.subheader("2. Навчання моделі")

    if st.button("Навчити модель", use_container_width=True):
        try:
            if st.session_state.dataset is None:
                raise ValueError("Спочатку потрібно завантажити або отримати дані.")

            X, y, prepared_df = prepare_dataset(st.session_state.dataset)

            if len(X) < 20:
                raise ValueError("Недостатньо даних для навчання моделі. Завантажте більший період.")

            result = train_and_evaluate_models(X, y)
            save_model_bundle(result["best_model"])

            st.session_state.trained = {
                "result": result,
                "prepared_df": prepared_df
            }

            st.success(
                f"Навчання завершено успішно. Найкраща модель: {result['best_model_name']}."
            )

        except Exception as error:
            st.error(f"Помилка під час навчання моделі: {error}")

    if st.session_state.trained is not None:
        result = st.session_state.trained["result"]

        st.write("Порівняння моделей за точністю:")
        st.dataframe(result["leaderboard"], use_container_width=True)

        st.write("Звіт класифікації:")
        st.dataframe(result["report_df"], use_container_width=True)

        cm = pd.DataFrame(
            result["confusion_matrix"],
            index=["Фактичний клас: 0", "Фактичний клас: 1"],
            columns=["Прогноз: 0", "Прогноз: 1"],
        )

        st.write("Матриця помилок моделі:")
        st.dataframe(cm, use_container_width=True)

# Блок прогнозу
st.subheader("3. Прогноз опадів")

if st.session_state.trained is not None:
    prepared_df = st.session_state.trained["prepared_df"]
    best_model = st.session_state.trained["result"]["best_model"]

    p1, p2 = st.columns(2)

    with p1:
        st.markdown("**Прогноз для вибраної дати з датасету**")

        available_dates = prepared_df["date"].dt.strftime("%Y-%m-%d").tolist()
        selected_date = st.selectbox("Оберіть дату", options=available_dates)

        if st.button("Зробити прогноз для вибраної дати", use_container_width=True):
            row = prepared_df.loc[
                prepared_df["date"].dt.strftime("%Y-%m-%d") == selected_date,
                MODEL_FEATURES
            ]

            probability = float(best_model.predict_proba(row)[0][1])

            st.info(
                f"{human_label(probability)}. "
                f"Ймовірність опадів = {probability:.2%}"
            )

    with p2:
        st.markdown("**Прогноз на наступний день**")

        if st.button("Зробити прогноз на наступний день", use_container_width=True):
            try:
                forecast_df = fetch_next_day_forecast_features(
                    float(latitude),
                    float(longitude)
                )

                forecast_df = enrich_features_for_prediction(forecast_df)
                row = forecast_df[MODEL_FEATURES]

                probability = float(best_model.predict_proba(row)[0][1])
                target_date = forecast_df.loc[0, "date"].strftime("%Y-%m-%d")

                st.success(
                    f"Дата прогнозу: {target_date}. "
                    f"{human_label(probability)}. "
                    f"Ймовірність опадів = {probability:.2%}"
                )

                st.write("Ознаки, використані для прогнозу:")
                st.dataframe(forecast_df, use_container_width=True)

            except Exception as error:
                st.error(f"Не вдалося отримати прогноз на наступний день: {error}")

else:
    st.warning("Спочатку підготуйте дані та натисніть кнопку «Навчити модель».")

# Нижній підпис
st.caption(
    "Стартовий файл weather_daily.csv додано для зручного запуску. "
    "За потреби можна повторно отримати актуальні дані з сервісу Open-Meteo."
)
