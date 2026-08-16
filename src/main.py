from pathlib import Path

from src.Limpieza import ETLEnergia
from src.modelos import ModeloEnergia


def main():
    print("Iniciando Proyecto 5: Predicción del Consumo de Energía en Costa Rica")

    # main.py está dentro de src, por eso usamos parent.parent para llegar a la raíz del proyecto
    ruta_proyecto = Path(__file__).resolve().parent.parent

    ruta_csv = ruta_proyecto / "data" / "raw" / "tarifas_aresep_2026.csv"

    print(f"Ruta base del proyecto: {ruta_proyecto}")
    print(f"Buscando CSV en: {ruta_csv}")

    if not ruta_csv.exists():
        print("ERROR: No se encontró el archivo CSV.")
        print("Verifica que el archivo exista exactamente en esta ruta:")
        print(ruta_csv)
        return

    print("Ejecutando proceso ETL...")

    etl = ETLEnergia(str(ruta_csv))
    df_final = etl.ejecutar_etl()

    print("Dataset final generado:")
    print(df_final.head())
    print(f"Cantidad de registros: {len(df_final)}")

    print("Entrenando modelos...")

    modelo = ModeloEnergia(df_final)
    resultados = modelo.entrenar_modelos()

    print("\nResultados finales:")
    print(resultados)

    print("\nMejor modelo:")
    print(resultados.head(1))


if __name__ == "__main__":
    main()