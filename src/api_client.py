import requests
import pandas as pd


class ClienteAPI:
    def obtener_demanda_cence(self):
        url = "https://apps.grupoice.com/CenceWeb/data/sen/json/DemandaMW"

        response = requests.get(url, timeout=30)
        response.raise_for_status()

        respuesta_json = response.json()

        if "data" not in respuesta_json:
            raise ValueError("La respuesta de CENCE no contiene la clave 'data'.")

        data = respuesta_json["data"]
        df = pd.DataFrame(data)

        print("Columnas detectadas en demanda CENCE:")
        print(df.columns.tolist())

        if df.empty:
            raise ValueError("La API de CENCE devolvió un DataFrame vacío.")

        if "fechaHora" not in df.columns:
            raise KeyError("No existe la columna 'fechaHora' en la respuesta de CENCE.")

        if "MW" not in df.columns:
            raise KeyError("No existe la columna 'MW' en la respuesta de CENCE.")

        df["fecha_hora"] = pd.to_datetime(df["fechaHora"], errors="coerce")
        df["mw"] = pd.to_numeric(df["MW"], errors="coerce")

        if "MW_P" in df.columns:
            df["mw_p"] = pd.to_numeric(df["MW_P"], errors="coerce")
        else:
            df["mw_p"] = None

        df["consumo_kwh"] = df["mw"] * 1000

        df = df[[
            "fecha_hora",
            "mw",
            "mw_p",
            "consumo_kwh"
        ]]

        df = df.dropna(subset=["fecha_hora", "mw", "consumo_kwh"])

        print("Demanda CENCE procesada:")
        print(df.head())

        return df

    def obtener_clima_open_meteo(self, fecha_inicio, fecha_fin):
        url = (
            "https://archive-api.open-meteo.com/v1/archive?"
            "latitude=9.93"
            "&longitude=-84.08"
            f"&start_date={fecha_inicio}"
            f"&end_date={fecha_fin}"
            "&hourly=temperature_2m,cloud_cover,wind_speed_10m"
            "&timezone=America/Costa_Rica"
        )

        response = requests.get(url, timeout=30)
        response.raise_for_status()

        respuesta_json = response.json()

        if "hourly" not in respuesta_json:
            raise ValueError("La respuesta de Open-Meteo no contiene la clave 'hourly'.")

        data = respuesta_json["hourly"]
        df = pd.DataFrame(data)

        print("Columnas detectadas en clima Open-Meteo:")
        print(df.columns.tolist())

        if df.empty:
            raise ValueError("La API de Open-Meteo devolvió un DataFrame vacío.")

        if "time" not in df.columns:
            raise KeyError("No existe la columna 'time' en la respuesta de Open-Meteo.")

        df["fecha_hora"] = pd.to_datetime(df["time"], errors="coerce")

        df = df.rename(columns={
            "temperature_2m": "temperatura_2m"
        })

        df = df[[
            "fecha_hora",
            "temperatura_2m",
            "cloud_cover",
            "wind_speed_10m"
        ]]

        return df
