import io
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from docx import Document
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
    titulo = st.text_input("Título", f"Regresión lineal para predecir {objetivo}")
    autor = st.text_input("Autor", "Emiliano Andrés Abadi")
    mejora = "mejora" if met_m["R²"] > met_s["R²"] else "no mejora"
    resumen = st.text_area("Resumen",
        f"Se aplicó regresión lineal para predecir {objetivo} a partir de {archivo.name}. "
        f"El modelo múltiple obtuvo un R² de {met_m['R²']:.3f} y un MAE de {met_m['MAE']:.2f}.")
    split = "al azar" if grupo == "Ninguna" else f"por grupos de {grupo}"
    desarrollo = st.text_area("Desarrollo de la aplicación",
        f"Se desarrolló una aplicación en Python con Streamlit y scikit-learn. El archivo tiene "
        f"{len(df)} filas y {df.shape[1]} columnas. Se descartaron las filas incompletas en las "
        f"variables elegidas y se usaron {len(limpio)}. La separación fue {split}, con "
        f"{prueba:.0%} para prueba. Variables predictoras: {', '.join(predictoras)}.")
    conclusiones = st.text_area("Conclusiones",
        f"El modelo múltiple {mejora} el R² del simple ({met_s['R²']:.3f} a {met_m['R²']:.3f}). "
        "Los coeficientes muestran asociaciones y no prueban causalidad.", height=150)

    doc = Document()
    doc.add_heading(titulo, 0)
    doc.add_paragraph(autor)
    for sec, texto in [("Resumen", resumen), ("Desarrollo de la aplicación", desarrollo)]:
        doc.add_heading(sec, 1)
        doc.add_paragraph(texto)
    doc.add_heading("Resultados", 1)
    for df_t in (tabla.rename_axis("Modelo").reset_index(), coef):
        t = doc.add_table(rows=1, cols=df_t.shape[1], style="Light List Accent 1")
        for i, c in enumerate(df_t.columns):
            t.rows[0].cells[i].text = str(c)
        for fila in df_t.itertuples(index=False):
            for celda, v in zip(t.add_row().cells, fila):
                celda.text = str(v)
        doc.add_paragraph()
    doc.add_heading("Conclusiones", 1)
    doc.add_paragraph(conclusiones)
    buf = io.BytesIO()
    doc.save(buf)
    st.download_button("Descargar informe en Word", buf.getvalue(), "informe_tp.docx")
