
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import seaborn as sns
import os

os.makedirs("graficos", exist_ok=True)


print("=" * 60)
print("PARTE 1: LECTURA Y EXPLORACIÓN DE DATOS")
print("=" * 60)


ventas = pd.read_csv("ventas.csv")
clientes = pd.read_csv("cliente.csv")


ventas_reducido = pd.read_csv("ventas.csv", usecols=["producto", "total"])
print("\n[Paso 3] Columnas seleccionadas con usecols (producto, total):")
print(ventas_reducido.head())

print("\n[Paso 4 - .shape]")
print(f"ventas.shape:   {ventas.shape}")
print(f"clientes.shape: {clientes.shape}")

print("\n[Paso 4 - .info() ventas]")
ventas.info()

print("\n[Paso 4 - .info() clientes]")
clientes.info()

print("\n[Paso 4 - .describe() ventas]")
print(ventas.describe())

print("\n[Paso 4 - .describe() clientes]")
print(clientes.describe())

print("\n[Paso 5] ventas.total (primeros 5):")
print(ventas.total.head())
print("\n[Paso 5] clientes.edad (primeros 5):")
print(clientes.edad.head())


ventas.index = ventas.id_venta
print("\n[Paso 6] Índice de ventas asignado a id_venta:")
print(ventas.index[:5])


ventas = ventas.reset_index(drop=True)


print("\n" + "=" * 60)
print("PARTE 2: LIMPIEZA DE DATOS")
print("=" * 60)

print("\n[ANTES - Nulos en clientes]")
print(clientes.isnull().sum())
print(f"\n[ANTES] Registros clientes: {len(clientes)}")
print(f"[ANTES] Registros ventas:   {len(ventas)}")


clientes_sin_nulos = clientes.dropna()
print(f"\n[Paso 1 - dropna] Filas tras dropna: {len(clientes_sin_nulos)}")


clientes["edad"] = clientes["edad"].fillna(0)
clientes["ciudad"] = clientes["ciudad"].fillna("Desconocida")
clientes["puntaje"] = clientes["puntaje"].fillna(clientes["puntaje"].median())
clientes["telefono"] = clientes["telefono"].fillna("Sin telefono")


print(f"\n[Antes - duplicados clientes]: {clientes.duplicated().sum()}")
clientes = clientes.drop_duplicates()
print(f"[Después - duplicados clientes]: {clientes.duplicated().sum()}")


clientes["salario"] = (
    clientes["salario"]
    .astype(str)
    .str.replace(r"[\$,\.]", "", regex=True)
    .str.strip()
)
clientes["salario"] = pd.to_numeric(clientes["salario"], errors="coerce")
clientes["salario"] = clientes["salario"].apply(lambda x: x if x and x > 0 else None)

clientes["edad"] = pd.to_numeric(clientes["edad"], errors="coerce")

clientes["edad"] = clientes["edad"].apply(
    lambda x: x if pd.notna(x) and 0 < x <= 120 else None
)


clientes["ciudad"] = (
    clientes["ciudad"]
    .str.strip()
    .str.title()
    .str.replace("Bógota", "Bogota")
    .str.replace("Bogóta", "Bogota")
    .str.replace("N/A", "Desconocida")
)
clientes["activo"] = clientes["activo"].astype(str).str.strip().str.upper()

clientes["activo"] = clientes["activo"].apply(
    lambda x: "SI" if x in ["SI", "S", "1", "TRUE"] else "NO"
)


clientes["fecha_registro"] = pd.to_datetime(
    clientes["fecha_registro"], errors="coerce", dayfirst=False
)
ventas["fecha_venta"] = pd.to_datetime(ventas["fecha_venta"], errors="coerce")


print("\n[DESPUÉS - Nulos en clientes]")
print(clientes.isnull().sum())
print(f"\n[DESPUÉS] Registros clientes: {len(clientes)}")
print(f"[DESPUÉS] Registros ventas:   {len(ventas)}")
print("\n[DESPUÉS - Tipos clientes]")
print(clientes.dtypes)


print("\n" + "=" * 60)
print("PARTE 3: TRANSFORMACIÓN Y ANÁLISIS")
print("=" * 60)


print("\n[Paso 1 - .loc] ventas filas 0-4, columnas producto y total:")
print(ventas.loc[0:4, ["producto", "total"]])

print("\n[Paso 1 - .iloc] ventas filas 0-4, columnas 0-2:")
print(ventas.iloc[0:5, 0:3])


print("\n[Paso 2 - groupby] Total ventas por categoría:")
ventas_por_categoria = ventas.groupby("categoria")["total"].sum()
print(ventas_por_categoria)

print("\n[Paso 2 - groupby] Ventas por método de pago:")
print(ventas.groupby("metodo_pago")["total"].sum())


grupo = ventas.groupby("canal")
ventas_online = grupo.get_group("Online")
print(f"\n[Paso 3 - Split&Combine] Ventas Online: {len(ventas_online)} registros")
print(ventas_online[["producto", "total"]].head())


df = pd.merge(ventas, clientes, on="id_cliente")
print(f"\n[Paso 4 - merge] DataFrame unido: {df.shape}")
print(df[["id_venta", "nombre", "producto", "total"]].head())


df_total = pd.concat([ventas, ventas])
print(f"\n[Paso 5 - concat] DataFrame duplicado con concat: {df_total.shape}")


print("\n" + "=" * 60)
print("PARTE 4: VISUALIZACIÓN")
print("=" * 60)

sns.set_theme(style="whitegrid")


fig, ax = plt.subplots(figsize=(9, 5))
ventas.groupby("categoria")["total"].sum().sort_values(ascending=False).plot(
    kind="bar", ax=ax, color=sns.color_palette("Blues_d", 5), edgecolor="black"
)
ax.set_title("Ventas por Categoría", fontsize=15, fontweight="bold")
ax.set_xlabel("Categoría")
ax.set_ylabel("Total ($)")
ax.tick_params(axis="x", rotation=30)
plt.tight_layout()
plt.savefig("graficos/grafico1_ventas_por_categoria.png", dpi=150)
plt.close()
print("[Gráfico 1] Guardado: graficos/grafico1_ventas_por_categoria.png")


fig, ax = plt.subplots(figsize=(8, 5))
sns.countplot(data=ventas, x="metodo_pago", ax=ax,
              palette="Set2", edgecolor="black")
ax.set_title("Distribución por Método de Pago", fontsize=15, fontweight="bold")
ax.set_xlabel("Método de Pago")
ax.set_ylabel("Cantidad de Ventas")
plt.tight_layout()
plt.savefig("graficos/grafico2_metodo_pago.png", dpi=150)
plt.close()
print("[Gráfico 2] Guardado: graficos/grafico2_metodo_pago.png")


clientes_grafico = clientes.dropna(subset=["salario", "puntaje"])
fig, ax = plt.subplots(figsize=(8, 5))
sns.scatterplot(data=clientes_grafico, x="salario", y="puntaje",
                hue="activo", palette={"SI": "#2ecc71", "NO": "#e74c3c"},
                s=80, ax=ax)
ax.set_title("Relación Salario vs Puntaje de Clientes", fontsize=15, fontweight="bold")
ax.set_xlabel("Salario ($)")
ax.set_ylabel("Puntaje")
plt.tight_layout()
plt.savefig("graficos/grafico3_salario_vs_puntaje.png", dpi=150)
plt.close()
print("[Gráfico 3] Guardado: graficos/grafico3_salario_vs_puntaje.png")


print("\n" + "=" * 60)
print("PARTE 5: DESAFÍO FINAL — PREGUNTAS DE NEGOCIO")
print("=" * 60)


cat_top = ventas.groupby("categoria")["total"].sum().idxmax()
cat_val = ventas.groupby("categoria")["total"].sum().max()
print(f"\n1. Categoría con más ingresos: {cat_top} (${cat_val:,.0f})")


canal_top = ventas.groupby("canal")["total"].sum().idxmax()
canal_val = ventas.groupby("canal")["total"].sum().max()
print(f"2. Canal con más ventas:       {canal_top} (${canal_val:,.0f})")


df_analisis = pd.merge(
    ventas.groupby("id_cliente")["total"].sum().reset_index(),
    clientes[["id_cliente", "salario"]].dropna(),
    on="id_cliente"
)
correlacion = df_analisis["salario"].corr(df_analisis["total"])
print(f"3. Correlación salario-compras: {correlacion:.2f} "
      f"({'Positiva' if correlacion > 0 else 'Negativa o nula'})")


metodo_top = ventas["metodo_pago"].value_counts().idxmax()
metodo_cnt = ventas["metodo_pago"].value_counts().max()
print(f"4. Método de pago más usado:   {metodo_top} ({metodo_cnt} veces)")


top5 = (
    ventas.groupby("id_cliente")["id_venta"]
    .count()
    .sort_values(ascending=False)
    .head(5)
    .reset_index()
)
top5.columns = ["id_cliente", "num_compras"]
top5 = top5.merge(clientes[["id_cliente", "nombre"]], on="id_cliente", how="left")
print("\n5. Top 5 clientes con más compras:")
print(top5[["id_cliente", "nombre", "num_compras"]].to_string(index=False))


ventas["mes"] = ventas["fecha_venta"].dt.month
ventas_por_mes = ventas.groupby("mes")["total"].sum()
print("\n[BONUS] Ventas por mes:")
print(ventas_por_mes)


fig, ax = plt.subplots(figsize=(9, 5))
ventas_por_mes.plot(kind="line", marker="o", ax=ax,
                    color="#3498db", linewidth=2, markersize=8)
ax.set_title("Evolución de Ventas por Mes", fontsize=15, fontweight="bold")
ax.set_xlabel("Mes")
ax.set_ylabel("Total ($)")
ax.set_xticks(ventas_por_mes.index)
ax.set_xticklabels(["Enero","Febrero","Marzo","Abril","Mayo"][:len(ventas_por_mes)])
plt.tight_layout()
plt.savefig("graficos/grafico4_bonus_ventas_mes.png", dpi=150)
plt.close()
print("[Gráfico BONUS] Guardado: graficos/grafico4_bonus_ventas_mes.png")

print("\n Taller completado exitosamente.")
