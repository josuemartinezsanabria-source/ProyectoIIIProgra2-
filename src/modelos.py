import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor


try:
    from xgboost import XGBRegressor
    XGBOOST_DISPONIBLE = True
except ImportError:
    XGBOOST_DISPONIBLE = False


class ModeloEnergia:
    def __init__(self, df):
        self.df = df.copy()
        self.modelos = {}
        self.resultados = {}

    def preparar_datos(self):
        columnas_x = [
            "hora",
            "dia_semana",
            "mes",
            "es_fin_semana",
            "temperatura_2m",
            "cloud_cover",
            "wind_speed_10m",
            "tarifa_promedio"
        ]

        columna_y = "consumo_kwh"

        df_modelo = self.df.dropna(subset=columnas_x + [columna_y])

        X = df_modelo[columnas_x]
        y = df_modelo[columna_y]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42
        )

        return X_train, X_test, y_train, y_test, columnas_x

    def entrenar_modelos(self):
        X_train, X_test, y_train, y_test, columnas_x = self.preparar_datos()

        modelos = {
            "Regresion Lineal": Pipeline([
                ("scaler", StandardScaler()),
                ("modelo", LinearRegression())
            ]),

            "KNN Regressor": Pipeline([
                ("scaler", StandardScaler()),
                ("modelo", KNeighborsRegressor(n_neighbors=5))
            ])
        }

        if XGBOOST_DISPONIBLE:
            modelos["XGBoost Regressor"] = XGBRegressor(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=4,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42
            )

        for nombre, modelo in modelos.items():
            print(f"Entrenando modelo: {nombre}")

            modelo.fit(X_train, y_train)
            predicciones = modelo.predict(X_test)

            mae = mean_absolute_error(y_test, predicciones)
            rmse = np.sqrt(mean_squared_error(y_test, predicciones))
            r2 = r2_score(y_test, predicciones)

            self.modelos[nombre] = modelo
            self.resultados[nombre] = {
                "MAE": mae,
                "RMSE": rmse,
                "R2": r2
            }

        df_resultados = pd.DataFrame(self.resultados).T
        df_resultados = df_resultados.sort_values(by="RMSE")

        print("\nResultados de modelos:")
        print(df_resultados)

        df_resultados.to_csv("data/processed/resultados_modelos.csv")

        return df_resultados

    def predecir(self, nombre_modelo, datos):
        if nombre_modelo not in self.modelos:
            raise ValueError(f"El modelo '{nombre_modelo}' no ha sido entrenado.")

        modelo = self.modelos[nombre_modelo]
        df_nuevo = pd.DataFrame([datos])

        prediccion = modelo.predict(df_nuevo)[0]

        return prediccion
