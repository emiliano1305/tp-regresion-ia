import io
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.shared import Inches
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split

st.set_page_config(page_title="Regresión lineal desde un CSV", layout="wide")
st.title("Regresión lineal desde un CSV")

@st.cache_data
def leer(contenido):
    for enc in ("utf-8", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(contenido), sep=None, engine="python", encoding=enc)
            df.columns = df.columns.str.strip()
            return df
        except UnicodeDecodeError:
            pass

archivo = st.file_uploader("Subí tu archivo CSV", type="csv")
if archivo is None:
    st.info("Subí un CSV para empezar, por ejemplo who_life_expectancy.csv.")
    st.stop()
try:
    df = leer(archivo.getvalue())
except Exception as e:
    st.error(f"No pude leer el archivo. Revisá que sea un CSV con encabezados. Detalle: {e}")
    st.stop()

num = df.select_dtypes("number").columns.tolist()
if len(num) < 2:
    st.error("El CSV necesita al menos dos columnas numéricas.")
    st.stop()

with st.sidebar:
    st.header("Configurar el modelo")
    objetivo = st.selectbox("Variable a predecir", num,
        index=num.index("Life expectancy") if "Life expectancy" in num else len(num) - 1)
    opciones = [c for c in num if c != objetivo]
    sugeridas = [c for c in ["Schooling", "Adult Mortality", "HIV/AIDS",
                 "Income composition of resources", "BMI"] if c in opciones]
    predictoras = st.multiselect("Variables predictoras", opciones,
                                 default=sugeridas or opciones[:3])
    simple = st.selectbox("Variable de la regresión simple", predictoras) if predictoras else None
    grupos = ["Ninguna"] + [c for c in df.columns if c not in num]
    grupo = st.selectbox("Separar entrenamiento y prueba por", grupos,
        index=grupos.index("Country") if "Country" in grupos else 0)
    prueba = st.slider("Proporción para prueba", 0.1, 0.4, 0.2, 0.05)

datos_tab, explo_tab, modelo_tab, informe_tab = st.tabs(
    ["Datos", "Exploración", "Modelo", "Informe"])

with datos_tab:
    a, b, c = st.columns(3)
    a.metric("Filas", len(df))
    b.metric("Columnas", df.shape[1])
    c.metric("Datos faltantes", int(df.isna().sum().sum()))
    st.dataframe(df.head(50))
    st.subheader("Faltantes por columna")
    st.dataframe(df.isna().sum().rename("faltantes").sort_values(ascending=False))
    st.subheader("Resumen estadístico")
    st.dataframe(df.describe().T)

with explo_tab:
    corr = df[num].corr()
    st.plotly_chart(px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                              height=700, title="Correlación entre variables"))
    x = st.selectbox("Comparar con la variable a predecir", opciones)
    st.plotly_chart(px.scatter(df, x=x, y=objetivo, opacity=0.4))
    st.plotly_chart(px.histogram(df, x=objetivo, nbins=50))

if not predictoras:
    st.warning("Elegí al menos una variable predictora en la barra lateral.")
    st.stop()

cols = [objetivo] + predictoras + ([grupo] if grupo != "Ninguna" else [])
limpio = df[cols].dropna().reset_index(drop=True)
if len(limpio) < 20 or (grupo != "Ninguna" and limpio[grupo].nunique() < 5):
    st.error("Quedan muy pocos datos o grupos. Cambiá las variables o la separación.")
    st.stop()

if grupo == "Ninguna":
    tr, te = train_test_split(np.arange(len(limpio)), test_size=prueba, random_state=42)
else:
    corte = GroupShuffleSplit(1, test_size=prueba, random_state=42)
    tr, te = next(corte.split(limpio, groups=limpio[grupo]))
real = limpio[objetivo].iloc[te]

def entrenar(vars_):
    m = LinearRegression().fit(limpio[vars_].iloc[tr], limpio[objetivo].iloc[tr])
    p = m.predict(limpio[vars_].iloc[te])
    return m, p, {"MSE": mean_squared_error(real, p),
                  "MAE": mean_absolute_error(real, p), "R²": r2_score(real, p)}

_, _, met_s = entrenar([simple])
modelo, pred, met_m = entrenar(predictoras)
tabla = pd.DataFrame([met_s, met_m], index=["Simple", "Múltiple"]).round(3)
coef = pd.DataFrame({"Variable": predictoras, "Coeficiente": modelo.coef_.round(4)})

with modelo_tab:
    st.write(f"Se usan {len(limpio)} filas completas: {len(tr)} para entrenar y {len(te)} para probar.")
    st.dataframe(tabla)
    st.dataframe(coef, hide_index=True)
    st.write(f"Término independiente: {modelo.intercept_:.4f}")
    fig = px.scatter(x=real, y=pred, opacity=0.5, title="Valores reales y predichos",
                     labels={"x": "Real", "y": "Predicho"})
    lim = [real.min(), real.max()]
    fig.add_scatter(x=lim, y=lim, mode="lines", name="Predicción perfecta")
    st.plotly_chart(fig)
    st.plotly_chart(px.scatter(x=pred, y=real - pred, opacity=0.5, title="Residuos",
                               labels={"x": "Predicho", "y": "Error"}))

with informe_tab:
    r2, mae = met_m["R²"], met_m["MAE"]
    variables = ", ".join(predictoras)
    efecto = modelo.coef_ * limpio[predictoras].iloc[tr].std().values
    orden = np.argsort(-np.abs(efecto))
    principal = predictoras[orden[0]]
    cambio = r2 - met_s["R²"]
    comparacion = "mejora" if cambio > 0 else "no mejora"
    ajuste = (f"explica el {r2:.0%} de la variación de {objetivo} en los datos de prueba"
              if r2 > 0 else "predice peor que usar el promedio")
    error = real - pred
    dentro = (np.abs(error) <= mae).mean()
    split = "al azar" if grupo == "Ninguna" else f"por grupos de {grupo}, sin repetir grupos entre entrenamiento y prueba"

    titulo = st.text_input("Título",
        f"Predicción de {objetivo} con regresión lineal simple y múltiple: análisis de {archivo.name}")
    autor = st.text_input("Autor", "Emiliano Andrés Abadi")

    def texto(seccion, valor):
        return st.text_area(seccion, valor, height=220)

    resumen = texto("Resumen",
        f"Este trabajo estudia en qué medida {variables} permiten estimar {objetivo}. "
        f"Se usó el archivo {archivo.name} y se compararon una regresión lineal simple (con {simple}) "
        f"y una múltiple, evaluadas con datos no usados en el entrenamiento. El modelo múltiple {ajuste}, "
        f"con un error absoluto medio (MAE) de {mae:.2f}, y {comparacion} al modelo simple "
        f"(R² {met_s['R²']:.3f} contra {r2:.3f}).")
    desarrollo = texto("Desarrollo de la aplicación",
        "La aplicación se programó en Python con Streamlit (interfaz), pandas (datos), "
        "scikit-learn (modelos), Plotly y Matplotlib (gráficos) y python-docx (informe).\n\n"
        "Funciona en estos pasos:\n"
        "1. El usuario sube un archivo CSV.\n"
        "2. La app muestra filas, columnas, datos faltantes y estadísticas.\n"
        "3. Grafica las correlaciones y la relación de cada variable con la que se quiere predecir.\n"
        "4. El usuario elige las variables y la forma de separar los datos.\n"
        "5. Entrena los dos modelos y calcula MSE, MAE y R².\n"
        "6. Genera este informe en Word.\n\n"
        f"El archivo tiene {len(df)} filas y {df.shape[1]} columnas. Se descartaron las filas con datos "
        f"faltantes en las columnas elegidas y quedaron {len(limpio)}: {len(tr)} para entrenar y "
        f"{len(te)} para probar. La separación fue {split}.")

    def figura(fig):
        b = io.BytesIO()
        fig.savefig(b, format="png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        return b.getvalue()

    nombres = [objetivo] + predictoras
    matriz = limpio[nombres].corr()
    fig, ax = plt.subplots(figsize=(7, 5.5))
    im = ax.imshow(matriz, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(nombres)), nombres, rotation=45, ha="right")
    ax.set_yticks(range(len(nombres)), nombres)
    for i in range(len(nombres)):
        for j in range(len(nombres)):
            ax.text(j, i, f"{matriz.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im)
    g_corr = figura(fig)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter(real, pred, s=10, alpha=0.5)
    ax.axline((real.mean(), real.mean()), slope=1, color="red")
    ax.set(xlabel="Valor real", ylabel="Valor predicho")
    g_pred = figura(fig)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter(pred, error, s=10, alpha=0.5)
    ax.axhline(0, color="red")
    ax.set(xlabel="Valor predicho", ylabel="Residuo (real - predicho)")
    g_res = figura(fig)

    fuerte = matriz[objetivo].drop(objetivo).abs().idxmax()
    signo = "sube" if modelo.coef_[orden[0]] > 0 else "baja"
    graficos = [
        ("Correlaciones", g_corr,
         f"La variable con relación lineal más fuerte con {objetivo} es {fuerte} "
         f"(r = {matriz.loc[fuerte, objetivo]:.2f}). Valores cercanos a 1 o -1 indican relación fuerte."),
        ("Valores reales y predichos", g_pred,
         f"Cuanto más cerca de la línea roja, mejor la predicción. El {dentro:.0%} de los casos de "
         f"prueba tiene un error menor o igual al MAE ({mae:.2f})."),
        ("Residuos", g_res,
         f"El error promedio es {error.mean():.2f} y el mayor error absoluto es {np.abs(error).max():.2f}. "
         "Si los puntos muestran una curva o se abren en abanico, el modelo lineal no captura bien la relación."),
    ]
    lectura = (
        f"El modelo múltiple {ajuste}. Su MSE es {met_m['MSE']:.2f} (penaliza más los errores grandes) "
        f"y su MAE es {mae:.2f}, en las unidades de {objetivo}. Comparado con la escala de cada variable, "
        f"la de mayor peso es {principal}: con las demás constantes, al aumentarla la predicción {signo}.")
    for nombre, png, explicacion in graficos:
        st.subheader(nombre)
        st.image(png)
        st.write(explicacion)
    resultados = texto("Interpretación de los resultados", lectura)
    conclusiones = texto("Conclusiones",
        f"La regresión múltiple {comparacion} a la simple (diferencia de R²: {cambio:+.3f}). "
        f"La variable con mayor peso en el modelo fue {principal}.\n\n"
        "Limitaciones: los coeficientes muestran asociaciones y no prueban causalidad; el modelo supone "
        "relaciones lineales; las variables predictoras pueden estar relacionadas entre sí, lo que afecta "
        "los coeficientes; se descartaron filas incompletas; y se evaluó una sola separación de los datos.\n\n"
        "Mejoras posibles: revisar valores atípicos, completar datos faltantes, usar validación cruzada y "
        "comparar con un árbol de decisión.")

    doc = Document()
    doc.add_heading(titulo, 0)
    doc.add_paragraph(autor)
    doc.add_heading("Resumen", 1)
    doc.add_paragraph(resumen)
    doc.add_heading("Desarrollo de la aplicación", 1)
    doc.add_paragraph(desarrollo)
    doc.add_heading("Resultados", 1)
    doc.add_paragraph(resultados)
    for df_t in (tabla.rename_axis("Modelo").reset_index(), coef):
        t = doc.add_table(rows=1, cols=df_t.shape[1], style="Light List Accent 1")
        for i, c in enumerate(df_t.columns):
            t.rows[0].cells[i].text = str(c)
        for fila in df_t.itertuples(index=False):
            for celda, v in zip(t.add_row().cells, fila):
                celda.text = str(v)
        doc.add_paragraph()
    for nombre, png, explicacion in graficos:
        doc.add_heading(nombre, 2)
        doc.add_picture(io.BytesIO(png), width=Inches(5.8))
        doc.add_paragraph(explicacion)
    doc.add_heading("Conclusiones", 1)
    doc.add_paragraph(conclusiones)
    buf = io.BytesIO()
    doc.save(buf)
    st.download_button("Descargar informe en Word", buf.getvalue(), "informe_tp.docx")
