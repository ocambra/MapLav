import io
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from scipy import stats

# ------------------------------
# Configuración general de la página
# ------------------------------
st.set_page_config(
    page_title="MapLav",
    layout="wide",
)

st.title("MapLav – Exploración de distribuciones")

st.markdown("""
Aplicación para analizar distribuciones de variables (p. ej. densidad, ángulos, etc.)
a partir de archivos de datos (CSV o Excel).

1. Sube un archivo de datos.
2. Elige la variable numérica a analizar (por defecto `density` si existe).
3. (Opcional) Elige una columna de agrupación (region, group, etc.).
4. Explora estadísticos, histogramas y comparaciones.
""")

# ------------------------------
# SIDEBAR – Configuración de entrada
# ------------------------------
st.sidebar.header("Configuración de entrada")

uploaded_file = st.sidebar.file_uploader(
    "Sube un archivo (.csv o .xlsx)",
    type=["csv", "xlsx"]
)

if uploaded_file is None:
    st.info("⬆️ Sube un archivo en la barra lateral para empezar.")
    st.stop()

# ------------------------------
# Carga de datos
# ------------------------------
try:
    if uploaded_file.name.lower().endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)
except Exception as e:
    st.error(f"Error al leer el archivo: {e}")
    st.stop()

st.subheader("Vista previa de los datos")
st.dataframe(df.head())

if df.empty:
    st.warning("El archivo no contiene filas. Revisa el contenido.")
    st.stop()

# ------------------------------
# Selección de columnas
# ------------------------------
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
all_cols = df.columns.tolist()
categorical_candidates = [c for c in all_cols if c not in numeric_cols]

if not numeric_cols:
    st.error("No se han encontrado columnas numéricas en el archivo.")
    st.stop()

st.sidebar.header("Variables")

# Variable principal a analizar
default_var = "density" if "density" in numeric_cols else numeric_cols[0]
var_col = st.sidebar.selectbox(
    "Variable numérica a analizar",
    options=numeric_cols,
    index=numeric_cols.index(default_var) if default_var in numeric_cols else 0
)

# Columna de agrupación (opcional)
group_options = ["(ninguna)"] + all_cols
group_col = st.sidebar.selectbox(
    "Columna de agrupación (opcional)",
    options=group_options,
    index=group_options.index("region") if "region" in all_cols else 0
)
if group_col == "(ninguna)":
    group_col = None

# Opciones del histograma
st.sidebar.header("Opciones de distribución")
bins = st.sidebar.slider("Número de bins del histograma", 5, 100, 30)
use_log = st.sidebar.checkbox("Usar log10(variable) para el análisis", value=False)

# ------------------------------
# Preparar serie de datos
# ------------------------------
series = df[var_col].dropna()

if series.empty:
    st.error(f"La columna `{var_col}` no contiene datos válidos.")
    st.stop()

if use_log:
    series = series[series > 0]
    series_transformed = np.log10(series)
    label_var = f"log10({var_col})"
else:
    series_transformed = series.copy()
    label_var = var_col

# ------------------------------
# 1. Estadísticos descriptivos globales
# ------------------------------
st.subheader(f"1. Estadísticos descriptivos – {label_var}")

desc = series_transformed.describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95])
desc = desc.rename({
    "50%": "50% (mediana)",
    "25%": "25%",
    "75%": "75%",
    "5%": "5%",
    "95%": "95%"
}, errors="ignore")

# Añadimos asimetría y curtosis
skew = stats.skew(series_transformed, bias=False)
kurt = stats.kurtosis(series_transformed, bias=False)

stats_table = pd.DataFrame(desc)
stats_table.loc["skewness"] = skew
stats_table.loc["kurtosis"] = kurt

st.dataframe(stats_table.style.format(precision=4))

# ------------------------------
# 2. Distribución global (histograma + KDE + CDF)
# ------------------------------
st.subheader(f"2. Distribución global de {label_var}")

col1, col2 = st.columns(2)

# Histograma + KDE
with col1:
    fig, ax = plt.subplots()
    ax.hist(series_transformed, bins=bins, density=True, alpha=0.6)
    try:
        kde = stats.gaussian_kde(series_transformed)
        xs = np.linspace(series_transformed.min(), series_transformed.max(), 200)
        ax.plot(xs, kde(xs))
    except Exception:
        # Por si hay muy pocos datos para KDE
        pass

    ax.set_xlabel(label_var)
    ax.set_ylabel("Densidad")
    ax.set_title("Histograma + KDE")
    st.pyplot(fig)

# CDF empírica
with col2:
    sorted_vals = np.sort(series_transformed)
    cdf = np.arange(1, len(sorted_vals) + 1) / len(sorted_vals)

    fig2, ax2 = plt.subplots()
    ax2.plot(sorted_vals, cdf, marker=".", linestyle="none")
    ax2.set_xlabel(label_var)
    ax2.set_ylabel("F(x)")
    ax2.set_title("Función de distribución acumulada (CDF)")
    st.pyplot(fig2)

# ------------------------------
# 3. Comparación entre grupos
# ------------------------------
st.subheader("3. Comparación entre grupos (opcional)")

if group_col is None:
    st.info("No se ha seleccionado columna de agrupación.")
else:
    if group_col not in df.columns:
        st.warning(f"La columna de agrupación `{group_col}` no existe en los datos.")
    else:
        valid_df = df[[group_col, var_col]].dropna()
        if use_log:
            valid_df = valid_df[valid_df[var_col] > 0].copy()
            valid_df[label_var] = np.log10(valid_df[var_col])
        else:
            valid_df[label_var] = valid_df[var_col]

        groups = valid_df[group_col].unique()
        selected_groups = st.multiselect(
            f"Elige grupos de `{group_col}` a comparar",
            options=list(groups),
            default=list(groups)
        )

        if not selected_groups:
            st.warning("Selecciona al menos un grupo.")
        else:
            data_by_group = [
                valid_df[valid_df[group_col] == g][label_var].dropna()
                for g in selected_groups
            ]

            # Boxplot por grupo
            fig3, ax3 = plt.subplots()
            ax3.boxplot(data_by_group, labels=selected_groups)
            ax3.set_ylabel(label_var)
            ax3.set_title(f"{label_var} por {group_col}")
            plt.xticks(rotation=45)
            st.pyplot(fig3)

            # Test estadístico simple
            if len(selected_groups) == 2:
                g1, g2 = selected_groups
                d1, d2 = data_by_group
                # Usamos Mann–Whitney por ser no paramétrico
                stat, pval = stats.mannwhitneyu(d1, d2, alternative="two-sided")
                st.markdown(
                    f"**Test Mann–Whitney** entre `{g1}` y `{g2}`: "
                    f"estadístico = {stat:.3g}, p = {pval:.3g}"
                )
            elif len(selected_groups) > 2:
                stat, pval = stats.kruskal(*data_by_group)
                st.markdown(
                    f"**Test Kruskal–Wallis** entre los grupos seleccionados: "
                    f"estadístico = {stat:.3g}, p = {pval:.3g}"
                )

# ------------------------------
# 4. Información de columnas espaciales (si existen)
# ------------------------------
st.subheader("4. Información espacial (si aplica)")

coord_cols = [c for c in ["x", "y", "z", "angle"] if c in df.columns]

if not coord_cols:
    st.info("No se han encontrado columnas espaciales típicas (`x`, `y`, `z`, `angle`).")
else:
    st.markdown("Se han detectado las siguientes columnas espaciales:")
    st.write(coord_cols)

    if "x" in df.columns and "y" in df.columns:
        st.markdown("Ejemplo de diagrama de dispersión `x`–`y` coloreado por la variable seleccionada:")
        scatter_df = df[[ "x", "y", var_col ]].dropna()
        if not scatter_df.empty:
            fig4, ax4 = plt.subplots()
            sc = ax4.scatter(scatter_df["x"], scatter_df["y"],
                             c=scatter_df[var_col], alpha=0.7)
            ax4.set_xlabel("x")
            ax4.set_ylabel("y")
            cbar = plt.colorbar(sc, ax=ax4)
            cbar.set_label(var_col)
            ax4.set_title(f"Mapa {var_col} en plano x–y")
            st.pyplot(fig4)
        else:
            st.info("No hay suficientes datos válidos en `x`, `y` y la variable seleccionada para el scatter.")
