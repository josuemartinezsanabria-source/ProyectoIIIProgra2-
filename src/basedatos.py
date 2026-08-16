import sqlite3
from pathlib import Path
import pandas as pd


class GestorBaseDatos:
    def __init__(self, ruta_db="database/energia_cr.db"):
        self.ruta_db = ruta_db
        Path("database").mkdir(exist_ok=True)

    def conectar(self):
        return sqlite3.connect(self.ruta_db)

    def crear_tablas(self):
        conexion = self.conectar()
        cursor = conexion.cursor()

        cursor.execute("""
        CREATE TABLE IF NOT EXISTS tarifas (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            mes_codigo INTEGER,
            expediente TEXT,
            resolucion TEXT,
            fecha_publicacion TEXT,
            mes TEXT,
            anio INTEGER,
            empresa TEXT,
            tipo_tarifa TEXT,
            descripcion_tarifa TEXT,
            bloque TEXT,
            tarifa REAL,
            pliego TEXT
        )
        """)

        cursor.execute("""
        CREATE TABLE IF NOT EXISTS demanda (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fecha_hora TEXT,
            mw REAL,
            mw_p REAL,
            consumo_kwh REAL
        )
        """)

        cursor.execute("""
        CREATE TABLE IF NOT EXISTS clima (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fecha_hora TEXT,
            temperatura_2m REAL,
            cloud_cover REAL,
            wind_speed_10m REAL
        )
        """)

        cursor.execute("""
        CREATE TABLE IF NOT EXISTS dataset_final (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fecha_hora TEXT,
            consumo_kwh REAL,
            mw REAL,
            hora INTEGER,
            dia_semana INTEGER,
            mes INTEGER,
            es_fin_semana INTEGER,
            temperatura_2m REAL,
            cloud_cover REAL,
            wind_speed_10m REAL,
            tarifa_promedio REAL
        )
        """)

        conexion.commit()
        conexion.close()

        print("Tablas creadas o verificadas correctamente en SQLite.")

    def guardar_dataframe(self, df, nombre_tabla, if_exists="replace"):
        conexion = self.conectar()

        df.to_sql(
            nombre_tabla,
            conexion,
            if_exists=if_exists,
            index=False
        )

        conexion.close()

        print(f"Datos guardados correctamente en la tabla {nombre_tabla}.")

    def leer_tabla(self, nombre_tabla):
        conexion = self.conectar()

        query = f"SELECT * FROM {nombre_tabla}"
        df = pd.read_sql(query, conexion)

        conexion.close()

        return df

    def leer_consulta(self, consulta_sql):
        conexion = self.conectar()

        df = pd.read_sql(consulta_sql, conexion)

        conexion.close()

        return df

    def ejecutar_consulta(self, consulta_sql):
        conexion = self.conectar()
        cursor = conexion.cursor()

        cursor.execute(consulta_sql)
        conexion.commit()

        conexion.close()