import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ========================================================================
# 1. PREPARACIÓN DEL ENTORNO Y CARGA (Lección 1 y 3)
# ========================================================================
output_dir = "ENTREGA_FINAL_MODULO_6"
if not os.path.exists(output_dir): os.makedirs(output_dir)

# Carga fresca para garantizar que la columna 'monto_compra' esté presente
df_input = pd.read_csv('clientes_ecommerce_raw.csv')

# --- PASO DE LIMPIEZA DE TABLA (Perfección del ejercicio) ---
def limpiar_dataset(data):
    df = data.copy()
    # Filtro IQR para la variable objetivo
    Q1, Q3 = df['monto_compra'].quantile([0.25, 0.75])
    IQR = Q3 - Q1
    df_clean = df[(df['monto_compra'] >= Q1 - 1.5*IQR) & 
                  (df['monto_compra'] <= Q3 + 1.5*IQR)].copy()
    return df_clean.drop_duplicates().reset_index(drop=True)

df_final = limpiar_dataset(df_input)

# ========================================================================
# 2. FEATURE ENGINEERING Y SPLIT (Lección 7)
# ========================================================================
df_final['intensidad_navegacion'] = df_final['tiempo_sitio_min'] * df_final['paginas_visitadas']

X = df_final.drop('monto_compra', axis=1)
y = df_final['monto_compra']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ========================================================================
# 3. PIPELINE DE PROCESAMIENTO PROFESIONAL
# ========================================================================
num_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
cat_features = X.select_dtypes(include=['object']).columns.tolist()

transformer = ColumnTransformer([
    ('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('std', StandardScaler())]), num_features),
    ('cat', Pipeline([('imp', SimpleImputer(strategy='most_frequent')), ('enc', OneHotEncoder(handle_unknown='ignore'))]), cat_features)
])

# ========================================================================
# 4. ENTRENAMIENTO Y CÁLCULO DE LAS 4 MÉTRICAS (Lección 4 y 6)
# ========================================================================
modelos_dict = {
    'Ridge Regression': Ridge(),
    'Gradient Boosting': GradientBoostingRegressor(random_state=42)
}

metricas_resumen = []

for nombre, mod in modelos_dict.items():
    # Pipeline completo
    regr_pipe = Pipeline([('pre', transformer), ('reg', mod)])
    regr_pipe.fit(X_train, y_train)
    y_pred = regr_pipe.predict(X_test)
    
    # Cálculos obligatorios
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    
    metricas_resumen.append({
        'Modelo': nombre, 'MAE': mae, 'MSE': mse, 'RMSE': rmse, 'R2': r2
    })

# ========================================================================
# 5. GENERACIÓN DE ENTREGABLES (Tabla y Gráficos)
# ========================================================================
# A. TABLA COMPARATIVA
df_metricas = pd.DataFrame(metricas_resumen)
df_metricas.to_csv(f"{output_dir}/tabla_comparativa.csv", index=False)

print("\n" + "="*50)
print("AUDITORÍA DE MÉTRICAS: PROYECTO MÓDULO 6")
print("="*50)
print(df_metricas.to_string(index=False))
print("="*50)

# B. GRÁFICOS DE DESEMPEÑO
fig, ax = plt.subplots(1, 2, figsize=(16, 6))

# Comparativa de Errores
df_plot = df_metricas.melt(id_vars='Modelo', value_vars=['MAE', 'MSE', 'RMSE'])
sns.barplot(data=df_plot, x='variable', y='value', hue='Modelo', ax=ax[0], palette='coolwarm')
ax[0].set_yscale('log')
ax[0].set_title('Comparativa de Errores (Escala Log)')

# Comparativa de R2 con etiquetas
sns.barplot(data=df_metricas, x='Modelo', y='R2', ax=ax[1], palette='viridis')
ax[1].set_title('Ajuste del Modelo: R²')
for p in ax[1].patches:
    ax[1].annotate(f'{p.get_height():.4f}', (p.get_x() + p.get_width() / 2., p.get_height()), 
                   ha='center', va='center', xytext=(0, 10), textcoords='offset points')

plt.tight_layout()
plt.savefig(f"{output_dir}/grafico_final_metricas.png")
plt.show()

# C. PERSISTENCIA DEL MODELO
joblib.dump(regr_pipe, f"{output_dir}/modelo_final_maestro.joblib")
print(f"\n✅ Todos los entregables han sido generados en la carpeta: {output_dir}")