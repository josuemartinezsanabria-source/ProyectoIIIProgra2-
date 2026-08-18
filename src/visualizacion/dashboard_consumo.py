# -*- coding: utf-8 -*-
"""
Dashboard - Prediccion del Consumo de Energia en Costa Rica
Proyecto 5 | Mariana Viquez Guzman y Josue Martinez Sanabria

Ejecutar con:
    streamlit run dashboard_consumo.py

Requisitos (pip install):
    streamlit pandas numpy matplotlib seaborn scikit-learn xgboost
    (si no tenes xgboost instalado, el dashboard usa GradientBoostingRegressor
     como reemplazo automatico, sin romperse)
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ============================================================
# CONFIGURACION GENERAL
# ============================================================
st.set_page_config(
    page_title="Consumo de Energia en Costa Rica",
    layout="wide",
    initial_sidebar_state="expanded",
)

sns.set_style("whitegrid")
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"

# matplotlib.cm.get_cmap fue eliminado en versiones recientes de matplotlib;
# matplotlib.colormaps[...] es la forma actual y funciona en todas las versiones.
DARK2 = matplotlib.colormaps["Dark2"]
ORRD = matplotlib.colormaps["OrRd"]

DIAS_ES = {
    0: "Lunes", 1: "Martes", 2: "Miercoles", 3: "Jueves",
    4: "Viernes", 5: "Sabado", 6: "Domingo",
}
ORDEN_DIAS = ["Lunes", "Martes", "Miercoles", "Jueves", "Viernes", "Sabado", "Domingo"]

# ============================================================
# ESTILOS (cajas de interpretacion gris con texto blanco)
# ============================================================
st.markdown(
    """
    <style>
    .interpretacion {
        background-color: #2f2f2f;
        color: #ffffff !important;
        padding: 14px 18px;
        border-radius: 10px;
        margin-top: -6px;
        margin-bottom: 28px;
        font-size: 15px;
        line-height: 1.4;
        border-left: 5px solid #E06C00;
    }
    .interpretacion b { color: #ffd28a; }
    .portada-titulo {
        text-align: center;
        font-size: 2.6rem;
        font-weight: 800;
        margin-bottom: 0px;
    }
    .portada-sub {
        text-align: center;
        font-size: 1.2rem;
        color: #666666;
        margin-top: 0px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def interpretacion(texto: str):
    """Caja gris con texto blanco para interpretar un grafico al instante."""
    st.markdown(f'<div class="interpretacion">{texto}</div>',
                unsafe_allow_html=True)


# ============================================================
# CARGA DE DATOS
# ============================================================
BASE_DIR = Path(__file__).resolve().parent


def detectar_columna(df: pd.DataFrame, candidatos: list[str]):
    """Busca la primera columna existente entre varios nombres posibles.
    Primero intenta coincidencia exacta (insensible a mayusculas), y si no
    encuentra nada, busca por coincidencia parcial (substring) para tolerar
    nombres de columna distintos a los esperados, p.ej. 'temp_c' o 'viento_kmh'."""
    cols_lower = {c.lower().strip(): c for c in df.columns}

    # 1) Coincidencia exacta
    for cand in candidatos:
        if cand.lower() in cols_lower:
            return cols_lower[cand.lower()]

    # 2) Coincidencia parcial: el candidato aparece dentro del nombre de columna,
    #    o el nombre de columna aparece dentro del candidato
    for cand in candidatos:
        cand_l = cand.lower()
        for col_l, col_original in cols_lower.items():
            if cand_l in col_l or col_l in cand_l:
                return col_original

    return None


@st.cache_data(show_spinner="Cargando dataset...")
def cargar_dataset():
    ruta = BASE_DIR / "dataset_final_energia_cr.csv"
    if not ruta.exists():
        return None, f"No se encontro el archivo: {ruta.name}"
    df = pd.read_csv(ruta)
    return df, None


@st.cache_data(show_spinner="Cargando resultados de modelos...")
def cargar_resultados():
    ruta = BASE_DIR / "resultados_modelos.csv"
    if not ruta.exists():
        return None, f"No se encontro el archivo: {ruta.name}"
    df = pd.read_csv(ruta)
    return df, None


df_raw, err_data = cargar_dataset()
df_res, err_res = cargar_resultados()

# ------------------------------------------------------------
# Deteccion flexible de columnas clave del dataset
# ------------------------------------------------------------
COL_MAP = {}
if df_raw is not None:
    COL_MAP["hora"] = detectar_columna(df_raw, ["hora", "hour", "hora_dia"])
    COL_MAP["dia_semana"] = detectar_columna(
        df_raw, ["dia_semana", "dia_semana_num", "weekday", "day_of_week", "dia"])
    COL_MAP["consumo"] = detectar_columna(
        df_raw, ["consumo_kwh", "consumo", "kwh", "demanda", "demanda_kwh"])
    COL_MAP["temperatura"] = detectar_columna(
        df_raw, ["temperature_2m", "temperatura", "temp", "temperature", "temp_c", "t2m"])
    COL_MAP["viento"] = detectar_columna(
        df_raw, ["windspeed_10m", "viento", "velocidad_viento", "wind_speed", "wind",
                 "windspeed", "vel_viento", "velocidad_del_viento"])
    COL_MAP["nubosidad"] = detectar_columna(
        df_raw, ["cloudcover", "nubosidad", "cobertura_nubosa", "cloud_cover"])
    COL_MAP["fecha"] = detectar_columna(
        df_raw, ["fecha", "date", "datetime", "time"])
    COL_MAP["tarifa"] = detectar_columna(
        df_raw, ["tarifa", "precio_kwh", "tarifa_colones"])

    # Normalizar dia de semana a texto en espanol si viene numerico
    if COL_MAP["dia_semana"]:
        col = COL_MAP["dia_semana"]
        if pd.api.types.is_numeric_dtype(df_raw[col]):
            df_raw["_dia_semana_txt"] = df_raw[col].map(DIAS_ES)
        else:
            df_raw["_dia_semana_txt"] = df_raw[col].astype(str).str.capitalize()
        COL_MAP["dia_semana_txt"] = "_dia_semana_txt"
    else:
        COL_MAP["dia_semana_txt"] = None

# ============================================================
# SIDEBAR - NAVEGACION Y FILTROS
# ============================================================
st.sidebar.title("Navegacion")
pagina = st.sidebar.radio(
    "Ir a:",
    ["Portada", "EDA - Consumo", "Clima y Correlaciones", "Predicciones del Modelo"],
)

st.sidebar.markdown("---")
if df_raw is not None:
    with st.sidebar.expander("Diagnostico de columnas"):
        st.caption("Columnas en el dataset:")
        st.code(", ".join(df_raw.columns.astype(str)), language=None)
        st.caption("Lo que el dashboard detecto para cada variable:")
        for clave, valor in COL_MAP.items():
            if clave == "dia_semana_txt":
                continue
            estado = valor if valor else "NO DETECTADA"
            st.write(f"- **{clave}**: {estado}")

st.sidebar.markdown("---")
st.sidebar.subheader("Filtros")

df_filtrado = None

if df_raw is not None and COL_MAP.get("hora") and COL_MAP.get("dia_semana_txt"):
    hora_min = int(df_raw[COL_MAP["hora"]].min())
    hora_max = int(df_raw[COL_MAP["hora"]].max())

    rango_horas = st.sidebar.slider(
        "Rango de horas del dia",
        min_value=hora_min, max_value=hora_max,
        value=(hora_min, hora_max), step=1,
    )

    dias_disponibles = [d for d in ORDEN_DIAS if d in df_raw[COL_MAP["dia_semana_txt"]].unique()]
    dias_sel = st.sidebar.multiselect(
        "Dias de la semana",
        options=dias_disponibles,
        default=dias_disponibles,
    )

    df_filtrado = df_raw[
        (df_raw[COL_MAP["hora"]] >= rango_horas[0])
        & (df_raw[COL_MAP["hora"]] <= rango_horas[1])
        & (df_raw[COL_MAP["dia_semana_txt"]].isin(dias_sel))
    ].copy()

    st.sidebar.caption(f"Registros filtrados: {len(df_filtrado):,} de {len(df_raw):,}")
else:
    df_filtrado = df_raw

# ============================================================
# PAGINA: PORTADA
# ============================================================
if pagina == "Portada":
    st.markdown('<p class="portada-titulo">Prediccion del Consumo de Energia en Costa Rica</p>',
                unsafe_allow_html=True)
    st.markdown('<p class="portada-sub">Analisis exploratorio, correlacion climatica y modelos '
                'de regresion para predecir la demanda electrica horaria</p>',
                unsafe_allow_html=True)

    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Estudiantes")
        st.markdown("- **Mariana Viquez Guzman**")
        st.markdown("- **Josue Martinez Sanabria**")
    with col2:
        st.markdown("### Fuentes de datos")
        st.markdown(
            "- Tarifas electricas - [ARESEP](https://aresep.go.cr/datos-abiertos/"
            "tarifas-electricidad-sistema-distribucion/)\n"
            "- Clima - [Open-Meteo API](https://api.open-meteo.com/v1/forecast)\n"
            "- Consumo horario - Base de datos propia (SQLite)"
        )

    st.markdown("---")

    if df_raw is not None:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("Registros", f"{len(df_raw):,}")
        with c2:
            if COL_MAP.get("consumo"):
                st.metric("Consumo promedio", f"{df_raw[COL_MAP['consumo']].mean():.1f} kWh")
        with c3:
            if COL_MAP.get("temperatura"):
                st.metric("Temp. promedio", f"{df_raw[COL_MAP['temperatura']].mean():.1f} C")
        with c4:
            if COL_MAP.get("dia_semana_txt"):
                st.metric("Dias cubiertos", df_raw[COL_MAP["dia_semana_txt"]].nunique())
    else:
        st.error(err_data or "No se pudo cargar el dataset.")

# ============================================================
# PAGINA: EDA - CONSUMO
# ============================================================
elif pagina == "EDA - Consumo":
    st.title("Analisis Exploratorio del Consumo")

    if df_raw is None:
        st.error(err_data)
    elif not COL_MAP.get("consumo") or not COL_MAP.get("hora"):
        st.warning("No se detectaron las columnas de 'consumo' y/o 'hora' en el dataset. "
                   "Revisa los nombres de columnas en dataset_final_energia_cr.csv.")
    else:
        # -------- Grafico 1: linea de consumo promedio por hora y dia --------
        st.subheader("Consumo promedio por hora, segun dia de la semana")

        if COL_MAP.get("dia_semana_txt"):
            resumen = (
                df_filtrado.groupby([COL_MAP["dia_semana_txt"], COL_MAP["hora"]])[COL_MAP["consumo"]]
                .mean().reset_index()
            )
            fig, ax = plt.subplots(figsize=(11, 5))
            dias_presentes = [d for d in ORDEN_DIAS if d in resumen[COL_MAP["dia_semana_txt"]].unique()]
            colores = DARK2(np.linspace(0, 1, max(len(dias_presentes), 1)))
            for color, dia in zip(colores, dias_presentes):
                sub = resumen[resumen[COL_MAP["dia_semana_txt"]] == dia].sort_values(COL_MAP["hora"])
                ax.plot(sub[COL_MAP["hora"]], sub[COL_MAP["consumo"]],
                        marker="o", markersize=3, linewidth=2, label=dia, color=color)
            ax.set_xlabel("Hora del dia")
            ax.set_ylabel("Consumo promedio (kWh)")
            ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)
            ax.set_xticks(range(0, 24, 2))
            fig.tight_layout()
            st.pyplot(fig)

            hora_pico = resumen.loc[resumen[COL_MAP["consumo"]].idxmax()]
            interpretacion(
                f"El consumo sube y baja bastante segun la hora. El punto mas alto lo vemos "
                f"como a las <b>{int(hora_pico[COL_MAP['hora']])}:00</b> el dia "
                f"<b>{hora_pico[COL_MAP['dia_semana_txt']]}</b> — probablemente cuando mas gente "
                f"esta activa en casa o trabajando. Ver estos picos ayuda a saber en que momentos "
                f"del dia se necesita mas energia disponible."
            )
        else:
            st.warning("No se detecto la columna de dia de la semana para este grafico.")

        st.markdown("---")

        # -------- Grafico 2: barras agrupadas hora x tipo de dia --------
        st.subheader("Consumo por hora: dias laborales vs. fin de semana")

        if COL_MAP.get("dia_semana_txt"):
            df_tipo = df_filtrado.copy()
            df_tipo["tipo_dia"] = np.where(
                df_tipo[COL_MAP["dia_semana_txt"]].isin(["Sabado", "Domingo"]),
                "Fin de semana", "Laboral"
            )
            resumen2 = df_tipo.groupby(["tipo_dia", COL_MAP["hora"]])[COL_MAP["consumo"]].mean().reset_index()
            pivot = resumen2.pivot(index=COL_MAP["hora"], columns="tipo_dia", values=COL_MAP["consumo"])

            fig2, ax2 = plt.subplots(figsize=(11, 5))
            x = np.arange(len(pivot.index))
            ancho = 0.4
            colores_barras = [ORRD(0.9), ORRD(0.45)]
            for i, col in enumerate(pivot.columns):
                ax2.bar(x + (i - 0.5) * ancho, pivot[col], width=ancho,
                        label=col, color=colores_barras[i % 2])
            ax2.set_xticks(x)
            ax2.set_xticklabels(pivot.index)
            ax2.set_xlabel("Hora del dia")
            ax2.set_ylabel("Consumo promedio (kWh)")
            ax2.legend()
            fig2.tight_layout()
            st.pyplot(fig2)

            interpretacion(
                "Aqui comparamos un dia normal de semana contra el fin de semana. Si las barras "
                "de la manana son mucho mas altas entre semana, tiene sentido: la gente se "
                "levanta a horarios parecidos para trabajar o estudiar. Los fines de semana "
                "suelen ser mas parejos porque cada quien se levanta a su hora."
            )

        st.markdown("---")

        # -------- Grafico 3: evolucion temporal de tarifa (si existe) --------
        if COL_MAP.get("tarifa") and COL_MAP.get("fecha"):
            st.subheader("Evolucion de la tarifa electrica")
            df_tar = df_raw[[COL_MAP["fecha"], COL_MAP["tarifa"]]].dropna().drop_duplicates()
            df_tar[COL_MAP["fecha"]] = pd.to_datetime(df_tar[COL_MAP["fecha"]], errors="coerce")
            df_tar = df_tar.dropna().sort_values(COL_MAP["fecha"])

            valores_unicos = df_tar[COL_MAP["tarifa"]].nunique()

            if valores_unicos <= 1:
                # La tarifa no cambio en el periodo de datos: una linea plana no dice mucho,
                # mejor mostrarlo como un dato puntual.
                valor_tarifa = df_tar[COL_MAP["tarifa"]].iloc[0]
                st.metric("Tarifa vigente", f"{valor_tarifa:,.1f} colones/kWh")
                interpretacion(
                    "La tarifa se mantuvo igual durante todo el periodo que cubren los datos, "
                    "asi que no hay una tendencia que graficar todavia. Cuando se agreguen datos "
                    "de mas meses, aqui se veria si sube o baja con el tiempo."
                )
            else:
                fig3, ax3 = plt.subplots(figsize=(11, 4))
                ax3.plot(df_tar[COL_MAP["fecha"]], df_tar[COL_MAP["tarifa"]],
                         marker="o", markersize=5, linewidth=2.5, color="#B32406")
                ax3.set_xlabel("Fecha")
                ax3.set_ylabel("Tarifa (colones/kWh)")
                ax3.margins(y=0.25)
                fig3.autofmt_xdate()
                fig3.tight_layout()
                st.pyplot(fig3)

                interpretacion(
                    "Esta linea muestra como ha subido o bajado la tarifa con el tiempo. Cuando "
                    "el precio sube, vale la pena revisar si la gente empieza a consumir menos "
                    "para ahorrar."
                )

# ============================================================
# PAGINA: CLIMA Y CORRELACIONES
# ============================================================
elif pagina == "Clima y Correlaciones":
    st.title("Relacion entre Consumo y Variables Climaticas")

    if df_raw is None:
        st.error(err_data)
    else:
        vars_clima = [v for v in ["temperatura", "viento", "nubosidad"] if COL_MAP.get(v)]

        if not vars_clima or not COL_MAP.get("consumo"):
            st.warning("No se detectaron suficientes columnas climaticas o de consumo en el dataset.")
        else:
            # -------- Heatmap de correlacion --------
            st.subheader("Mapa de correlacion")
            cols_corr = [COL_MAP["consumo"]] + [COL_MAP[v] for v in vars_clima]
            corr = df_filtrado[cols_corr].corr()

            fig, ax = plt.subplots(figsize=(7, 6))
            sns.heatmap(corr, annot=True, fmt=".2f", cmap="OrRd", ax=ax,
                        cbar_kws={"label": "Correlacion"}, square=True,
                        annot_kws={"size": 11})
            fig.tight_layout()
            st.pyplot(fig)

            corr_consumo = corr[COL_MAP["consumo"]].drop(COL_MAP["consumo"])
            var_mas_fuerte = corr_consumo.abs().idxmax()
            signo = "sube junto con" if corr_consumo[var_mas_fuerte] > 0 else "baja cuando sube"
            interpretacion(
                f"De todas las variables del clima, <b>{var_mas_fuerte}</b> es la que mas se "
                f"relaciona con el consumo: cuando esta {signo} el consumo "
                f"(correlacion de {corr_consumo[var_mas_fuerte]:.2f}). Los valores cercanos a 0 "
                f"en el mapa quieren decir que esa variable casi no influye por si sola."
            )

            st.markdown("---")

            # -------- Dispersion por variable climatica --------
            st.subheader("Consumo vs. variables climaticas")
            cols_disp = st.columns(len(vars_clima))
            for i, var in enumerate(vars_clima):
                with cols_disp[i]:
                    fig_s, ax_s = plt.subplots(figsize=(4.5, 4))
                    x_vals = df_filtrado[COL_MAP[var]]
                    y_vals = df_filtrado[COL_MAP["consumo"]]
                    ax_s.scatter(x_vals, y_vals, alpha=0.85, s=40,
                                 color="#B32406", edgecolors="white", linewidths=0.5)

                    # Linea de tendencia para facilitar la lectura del patron
                    datos_validos = pd.DataFrame({"x": x_vals, "y": y_vals}).dropna()
                    if len(datos_validos) >= 2:
                        pendiente, intercepto = np.polyfit(datos_validos["x"], datos_validos["y"], 1)
                        x_linea = np.linspace(datos_validos["x"].min(), datos_validos["x"].max(), 50)
                        ax_s.plot(x_linea, pendiente * x_linea + intercepto,
                                  color="#2f2f2f", linewidth=2, linestyle="--")

                    ax_s.set_xlabel(var.capitalize())
                    ax_s.set_ylabel("Consumo (kWh)")
                    ax_s.ticklabel_format(axis="y", style="plain")
                    ax_s.yaxis.set_major_formatter(
                        plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
                    ax_s.tick_params(axis="y", labelsize=8)
                    fig_s.tight_layout()
                    st.pyplot(fig_s)

            interpretacion(
                "Cada punto es un registro real. La linea punteada muestra la tendencia general: "
                "si va subiendo, esa variable y el consumo suben juntos; si va bajando, van en "
                "sentido contrario. Si los puntos estan muy regados sin seguir la linea, esa "
                "variable por si sola no explica mucho del consumo."
            )

# ============================================================
# PAGINA: PREDICCIONES DEL MODELO
# ============================================================
elif pagina == "Predicciones del Modelo":
    st.title("Resultados y Prediccion del Modelo")

    # -------- Tabla de resultados ya calculados --------
    st.subheader("Comparacion de modelos entrenados")
    if df_res is None:
        st.error(err_res)
    else:
        st.dataframe(df_res, use_container_width=True)

        col_modelo = detectar_columna(df_res, ["modelo", "model", "algoritmo", "unnamed: 0"])
        if not col_modelo:
            # Si no hay una columna con nombre reconocible, usamos la primera columna
            # de texto (normalmente ahi quedan los nombres de los modelos al exportar el CSV)
            columnas_texto = df_res.select_dtypes(include="object").columns
            if len(columnas_texto) > 0:
                col_modelo = columnas_texto[0]

        col_r2 = detectar_columna(df_res, ["r2", "r2_score", "r_cuadrado"])
        col_rmse = detectar_columna(df_res, ["rmse", "raiz_ecm"])
        col_mae = detectar_columna(df_res, ["mae", "error_absoluto_medio"])

        metricas_disp = [c for c in [col_r2, col_rmse, col_mae] if c]
        if col_modelo and metricas_disp:
            fig, axes = plt.subplots(1, len(metricas_disp), figsize=(5 * len(metricas_disp), 4.5))
            if len(metricas_disp) == 1:
                axes = [axes]
            colores = DARK2(np.linspace(0, 1, len(df_res)))
            for ax, met in zip(axes, metricas_disp):
                ax.bar(df_res[col_modelo], df_res[met], color=colores)
                ax.set_title(met.upper())
                ax.set_xlabel("")
                ax.tick_params(axis="x", rotation=20)
            fig.tight_layout()
            st.pyplot(fig)

            if col_r2:
                mejor = df_res.loc[df_res[col_r2].idxmax(), col_modelo]
                interpretacion(
                    f"De los tres modelos que se probaron, <b>{mejor}</b> fue el que mejor "
                    f"predijo el consumo real (tiene el R2 mas alto). En pocas palabras: entre "
                    f"mas cerca de 1 este el R2, mas confiable es la prediccion del modelo."
                )

    st.markdown("---")

    # -------- Prediccion interactiva (entrenamiento en vivo, sin .pkl) --------
    st.subheader("Simulador de prediccion")
    st.caption("Mové los controles y mirá cuánto consumo predice cada modelo para ese "
               "escenario. Es una forma rápida de comparar cómo responde cada uno ante "
               "distintas condiciones de hora, clima y día.")

    columnas_necesarias = ["hora", "dia_semana", "temperatura", "viento", "nubosidad", "consumo"]
    faltantes = [c for c in columnas_necesarias if not COL_MAP.get(c)]

    if df_raw is None:
        st.error("No se puede simular sin el dataset original.")
    elif faltantes:
        st.warning(f"Faltan columnas para entrenar el simulador: {', '.join(faltantes)}. "
                   "Revisa los nombres de columnas del dataset.")
    else:
        @st.cache_resource(show_spinner="Entrenando modelos...")
        def entrenar_modelos(_df):
            from sklearn.linear_model import LinearRegression
            from sklearn.neighbors import KNeighborsRegressor
            from sklearn.model_selection import train_test_split

            X = _df[[COL_MAP["hora"], COL_MAP["dia_semana"], COL_MAP["temperatura"],
                     COL_MAP["viento"], COL_MAP["nubosidad"]]].dropna()
            y = _df.loc[X.index, COL_MAP["consumo"]]

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42)

            modelos = {
                "Regresion Lineal": LinearRegression(),
                "KNN": KNeighborsRegressor(n_neighbors=7),
            }
            try:
                from xgboost import XGBRegressor
                modelos["XGBoost"] = XGBRegressor(
                    n_estimators=200, max_depth=5, learning_rate=0.08, random_state=42)
            except ImportError:
                from sklearn.ensemble import GradientBoostingRegressor
                modelos["XGBoost (fallback GB)"] = GradientBoostingRegressor(random_state=42)

            entrenados = {}
            for nombre, modelo in modelos.items():
                modelo.fit(X_train, y_train)
                entrenados[nombre] = modelo
            return entrenados

        try:
            modelos_entrenados = entrenar_modelos(df_raw)

            c1, c2, c3 = st.columns(3)
            with c1:
                hora_sim = st.slider("Hora", 0, 23, 18)
                dia_sim_txt = st.selectbox("Dia de la semana", ORDEN_DIAS, index=0)
                dia_sim_num = ORDEN_DIAS.index(dia_sim_txt)
            with c2:
                temp_sim = st.slider(
                    "Temperatura (C)",
                    float(df_raw[COL_MAP["temperatura"]].min()),
                    float(df_raw[COL_MAP["temperatura"]].max()),
                    float(df_raw[COL_MAP["temperatura"]].mean()),
                )
                viento_sim = st.slider(
                    "Velocidad del viento",
                    float(df_raw[COL_MAP["viento"]].min()),
                    float(df_raw[COL_MAP["viento"]].max()),
                    float(df_raw[COL_MAP["viento"]].mean()),
                )
            with c3:
                nube_sim = st.slider(
                    "Cobertura nubosa (%)",
                    float(df_raw[COL_MAP["nubosidad"]].min()),
                    float(df_raw[COL_MAP["nubosidad"]].max()),
                    float(df_raw[COL_MAP["nubosidad"]].mean()),
                )

            entrada = pd.DataFrame([{
                COL_MAP["hora"]: hora_sim,
                COL_MAP["dia_semana"]: dia_sim_num,
                COL_MAP["temperatura"]: temp_sim,
                COL_MAP["viento"]: viento_sim,
                COL_MAP["nubosidad"]: nube_sim,
            }])

            predicciones = {nombre: modelo.predict(entrada)[0]
                             for nombre, modelo in modelos_entrenados.items()}

            fig, ax = plt.subplots(figsize=(7, 4))
            colores = DARK2(np.linspace(0, 1, len(predicciones)))
            ax.bar(list(predicciones.keys()), list(predicciones.values()), color=colores)
            ax.set_ylabel("Consumo predicho (kWh)")
            fig.tight_layout()
            st.pyplot(fig)

            interpretacion(
                f"Con esas condiciones ({hora_sim}:00 h, {dia_sim_txt}, {temp_sim:.1f} C), "
                f"las predicciones andan entre {min(predicciones.values()):,.0f} y "
                f"{max(predicciones.values()):,.0f} kWh segun el modelo. Si un modelo se aleja "
                f"mucho de los otros, es señal de que le está dando más peso a ciertas "
                f"variables que los demás."
            )
        except Exception as e:
            st.error(f"No fue posible entrenar el simulador en este momento: {e}")


#ejecutar en terminal con el comando pip install -r requirements.txt  y   streamlit run dashboard_consumo.py