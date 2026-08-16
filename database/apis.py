import pandas as pd
import requests
#carga api demandamaximaanno
url_demanda = "https://apps.grupoice.com/CenceWeb/data/sen/json/DemandaMW"

response = requests.get(url_demanda)
data = response.json()["data"]

df_demanda = pd.DataFrame(data)

df_demanda["fecha_hora"] = pd.to_datetime(df_demanda["fechaHora"])
df_demanda["MW"] = pd.to_numeric(df_demanda["MW"], errors="coerce")
df_demanda["consumo_kwh"] = df_demanda["MW"] * 1000
#Carga api desde open-meteo
url_clima = ("https://archive-api.open-meteo.com/v1/archive?latitude=9.93&longitude=-84.08&start_date=2024-01-01&end_date=2024-12-31&hourly=temperature_2m,cloud_cover,wind_speed_10m&timezone=America/Costa_Rica")

response = requests.get(url_clima)
clima = response.json()["hourly"]

df_clima = pd.DataFrame(clima)
df_clima["fecha_hora"] = pd.to_datetime(df_clima["time"])

#Unir demanda y clima
df = pd.merge(df_demanda, df_clima, on="fecha_hora", how="inner")