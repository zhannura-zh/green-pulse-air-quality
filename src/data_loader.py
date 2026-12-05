import io
import os
import zipfile
import urllib.request
import numpy as np
import pandas as pd

# Координаты и тип застройки 12 станций Пекина (критично для Stage 3 — доказательства неслучайности слепых зон)
STATION_META = {
    "Aotizhongxin":  {"lat": 39.982, "lon": 116.397, "zone": "urban_core"},
    "Changping":     {"lat": 40.217, "lon": 116.230, "zone": "suburban"},
    "Dingling":      {"lat": 40.292, "lon": 116.220, "zone": "rural_background"},
    "Dongsi":        {"lat": 39.929, "lon": 116.417, "zone": "urban_core"},
    "Guanyuan":      {"lat": 39.929, "lon": 116.339, "zone": "urban_core"},
    "Gucheng":       {"lat": 39.914, "lon": 116.184, "zone": "industrial_west"},
    "Huairou":       {"lat": 40.328, "lon": 116.628, "zone": "rural_north"},
    "Nongzhanguan":  {"lat": 39.937, "lon": 116.461, "zone": "urban_core"},
    "Shunyi":        {"lat": 40.127, "lon": 116.655, "zone": "suburban_industrial"},
    "Tiantan":       {"lat": 39.886, "lon": 116.407, "zone": "urban_south"},
    "Wanliu":        {"lat": 39.987, "lon": 116.287, "zone": "urban_northwest"},
    "Wanshouxigong": {"lat": 39.878, "lon": 116.352, "zone": "urban_south"},
}

UCI_URL = "https://archive.ics.uci.edu/static/public/501/beijing+multi+site+air+quality+data.zip"

def download_and_prepare_beijing(data_dir: str = "data") -> pd.DataFrame:
    os.makedirs(data_dir, exist_ok=True)
    processed_path = os.path.join(data_dir, "beijing_daily.parquet")
    
    if os.path.exists(processed_path):
        return pd.read_parquet(processed_path)

    print("Скачивание датасета Beijing Multi-Site Air-Quality из UCI...")
    req = urllib.request.urlopen(UCI_URL)
    outer_zip = zipfile.ZipFile(io.BytesIO(req.read()))
    
    # Внутри внешнего архива лежит PRSA_Data_20130301-20170228.zip
    inner_zip_name = [n for n in outer_zip.namelist() if n.endswith(".zip")][0]
    inner_zip = zipfile.ZipFile(io.BytesIO(outer_zip.read(inner_zip_name)))

    dfs = []
    for name in inner_zip.namelist():
        if name.endswith(".csv"):
            df = pd.read_csv(inner_zip.open(name))
            dfs.append(df)

    raw_df = pd.concat(dfs, ignore_index=True)
    raw_df["date"] = pd.to_datetime(raw_df[["year", "month", "day"]])

    # Признаки загрязнителей и метеоусловий
    features = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
    
    # Интерполяция коротких пропусков внутри каждой станции по времени
    raw_df = raw_df.sort_values(["station", "date", "hour"])
    raw_df[features] = raw_df.groupby("station")[features].transform(
        lambda g: g.interpolate(method="linear", limit=6)
    )

    # Агрегация в дневные показатели (среднее + суточный размах PM2.5 для детекции температурной инверсии)
    daily = raw_df.groupby(["station", "date", "year", "month"], as_index=False).agg(
        PM25_mean=("PM2.5", "mean"),
        PM25_max=("PM2.5", "max"),
        PM25_std=("PM2.5", "std"),
        PM10_mean=("PM10", "mean"),
        SO2_mean=("SO2", "mean"),
        NO2_mean=("NO2", "mean"),
        CO_mean=("CO", "mean"),
        O3_mean=("O3", "mean"),
        TEMP_mean=("TEMP", "mean"),
        PRES_mean=("PRES", "mean"),
        DEWP_mean=("DEWP", "mean"),
        RAIN_sum=("RAIN", "sum"),
        WSPM_mean=("WSPM", "mean"),
    ).dropna()

    # Инженерные признаки для разделения режимов:
    # 1. Разница температуры и точки росы (индикатор влажности и тумана/инверсии)
    daily["TEMP_DEWP_spread"] = daily["TEMP_mean"] - daily["DEWP_mean"]
    # 2. Отношение SO2 / NO2 (разделяет угольное отопление зимой и автомобильный трафик)
    daily["SO2_NO2_ratio"] = daily["SO2_mean"] / (daily["NO2_mean"] + 1e-5)
    # 3. Сезон отопления в Пекине (15 ноября — 15 марта)
    daily["is_heating_season"] = daily["month"].isin([11, 12, 1, 2, 3]).astype(int)

    # Добавляем метаданные станций
    for col in ["lat", "lon", "zone"]:
        daily[col] = daily["station"].map(lambda s: STATION_META[s][col])

    daily.to_parquet(processed_path, index=False)
    print(f"Готово! Сохранено {len(daily)} станция-дней в {processed_path}")
    return daily

if __name__ == "__main__":
    download_and_prepare_beijing()
