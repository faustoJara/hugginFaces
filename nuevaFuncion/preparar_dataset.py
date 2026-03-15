import kagglehub
import pandas as pd
import os

print("1. Descargando dataset desde Kaggle...")
path = kagglehub.dataset_download("ziya07/contextual-sentiment-feedback-dataset")
archivos_csv = [f for f in os.listdir(path) if f.endswith('.csv')]
ruta_completa_csv = os.path.join(path, archivos_csv[0])

# Cargar el dataset original
df_base = pd.read_csv(ruta_completa_csv)

# Quedarnos solo con las columnas que nos importan y renombrarlas
df_limpio = df_base[['feedback_text', 'response_required']].copy()
df_limpio = df_limpio.rename(columns={'feedback_text': 'text', 'response_required': 'label'})
df_limpio = df_limpio.dropna()

# Separar por clases (0 = Normal, 1 = Urgente/Problema)
df_clase_0 = df_limpio[df_limpio['label'] == 0]
df_clase_1 = df_limpio[df_limpio['label'] == 1]

print("\n2. Generando Dataset 1: Equilibrado (Control)...")
df_ds1 = pd.concat([df_clase_0.sample(500, replace=True), df_clase_1.sample(500, replace=True)]).sample(frac=1)
df_ds1.to_csv("dataset_1_equilibrado.csv", index=False)

print("3. Generando Dataset 2: Reducido (Impacto del tamaño)...")
df_ds2 = pd.concat([df_clase_0.sample(100, replace=True), df_clase_1.sample(100, replace=True)]).sample(frac=1)
df_ds2.to_csv("dataset_2_reducido.csv", index=False)

print("4. Generando Dataset 3: Desequilibrado (Simulación real)...")
# Aquí ponemos muchos comentarios normales y muy pocos urgentes
df_ds3 = pd.concat([df_clase_0.sample(900, replace=True), df_clase_1.sample(100, replace=True)]).sample(frac=1)
df_ds3.to_csv("dataset_3_desequilibrado.csv", index=False)

print("\n¡Éxito! Ya tienes tus 3 archivos CSV en tu carpeta listos para entrenar.")