import pandas as pd
from pathlib import Path

from src.api_client import ClienteAPI
from src.basedatos import GestorBaseDatos


class ETLEnergia:
    def __init__(self, ruta_csv):
        self.ruta_csv = ruta_csv
        self.db = GestorBaseDatos()
        self.api = ClienteAPI()

    def cargar_tarifas_aresep(self):
        df = pd.read_csv(self.ruta_csv)

        df.columns = df.columns.str.strip()

        df = df.rename(columns={
            "Mes Cód.": "mes_codigo",
            "Expediente": "expediente",
            "Resolución": "resolucion",
            "Fecha de Publicación": "fecha_publicacion",
            "Mes": "mes",
            "Año": "anio",
            "Empresa": "empresa",
            "Tipo Tarifa": "tipo_tarifa",
            "Descripción Tarifa": "descripcion_tarifa",
            "Bloque": "bloque",
            "Tarifa": "tarifa",
            "Pliego": "pliego"
        })

        if "tarifa" in df.columns:
            df["tarifa"] = pd.to_numeric(df["tarifa"], errors="coerce")

        if "anio" in df.columns:
            df["anio"] = pd.to_numeric(df["anio"], errors="coerce")

        if "mes_codigo" in df.columns:
            df["mes_codigo"] = pd.to_numeric(df["mes_codigo"], errors="coerce")

        if "empresa" in df.columns:
            df["empresa"] = df["empresa"].astype(str).str.strip()

        if "tipo_tarifa" in df.columns:
            df["tipo_tarifa"] = df["tipo_tarifa"].astype(str).str.strip()

        if "descripcion_tarifa" in df.columns:
            df["descripcion_tarifa"] = df["descripcion_tarifa"].astype(str).str.strip()

        if "bloque" in df.columns:
            df["bloque"] = df["bloque"].astype(str).str.strip()

        return df

    def calcular_tarifa_promedio(self, df_tarifas):
        if "tarifa" not in df_tarifas.columns:
            return 0

        tarifa_promedio = df_tarifas["tarifa"].dropna().mean()

        if pd.isna(tarifa_promedio):
            return 0

        return tarifa_promedio

    def ejecutar_etl(self):
        Path("data/processed").mkdir(parents=True, exist_ok=True)

        self.db.crear_tablas()

        print("Cargando tarifas ARESEP...")
        df_tarifas = self.cargar_tarifas_aresep()
        self.db.guardar_dataframe(df_tarifas, "tarifas")

        print("Cargando demanda CENCE...")
        df_demanda = self.api.obtener_demanda_cence()

        fecha_inicio = df_demanda["fecha_hora"].min().strftime("%Y-%m-%d")
        fecha_fin = df_demanda["fecha_hora"].max().strftime("%Y-%m-%d")

        print(f"Cargando clima Open-Meteo desde {fecha_inicio} hasta {fecha_fin}...")
        df_clima = self.api.obtener_clima_open_meteo(fecha_inicio, fecha_fin)

        print("Columnas df_demanda:")
        print(df_demanda.columns.tolist())

        print("Columnas df_clima antes de normalizar:")
        print(df_clima.columns.tolist())

        if "temperature_2m" in df_clima.columns and "temperatura_2m" not in df_clima.columns:
            df_clima = df_clima.rename(columns={
                "temperature_2m": "temperatura_2m"
            })

        print("Columnas df_clima después de normalizar:")
        print(df_clima.columns.tolist())

        print("Guardando demanda y clima en SQLite...")
        self.db.guardar_dataframe(df_demanda, "demanda")
        self.db.guardar_dataframe(df_clima, "clima")

        print("Uniendo demanda con clima...")
        df_final = pd.merge(
            df_demanda,
            df_clima,
            on="fecha_hora",
            how="inner"
        )

        print("Columnas df_final después del merge:")
        print(df_final.columns.tolist())

        df_final["fecha_hora"] = pd.to_datetime(df_final["fecha_hora"])
        df_final["hora"] = df_final["fecha_hora"].dt.hour
        df_final["dia_semana"] = df_final["fecha_hora"].dt.dayofweek
        df_final["mes"] = df_final["fecha_hora"].dt.month
        df_final["es_fin_semana"] = df_final["dia_semana"].isin([5, 6]).astype(int)

        tarifa_promedio = self.calcular_tarifa_promedio(df_tarifas)
        df_final["tarifa_promedio"] = tarifa_promedio

        columnas_requeridas = [
            "fecha_hora",
            "consumo_kwh",
            "mw",
            "hora",
            "dia_semana",
            "mes",
            "es_fin_semana",
            "temperatura_2m",
            "cloud_cover",
            "wind_speed_10m",
            "tarifa_promedio"
        ]

        for columna in columnas_requeridas:
            if columna not in df_final.columns:
                raise KeyError(
                    f"Falta la columna requerida: {columna}. "
                    f"Columnas disponibles: {df_final.columns.tolist()}"
                )

        df_final = df_final[columnas_requeridas]

        self.db.guardar_dataframe(df_final, "dataset_final")

        df_final.to_csv(
            "data/processed/dataset_final_energia_cr.csv",
            index=False,
            encoding="utf-8-sig"
        )

        print("ETL finalizado correctamente.")
        print(df_final.head())

        return df_final