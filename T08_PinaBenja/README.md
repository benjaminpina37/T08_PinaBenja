# Test 08 — Diagnóstico de Fuga de Información y Referencia Física en Vigas en Voladizo

* **Asignatura:** Herramientas Computacionales para Ingeniería II (Unidad 4)
* **Institución:** Departamento de Ingeniería en Obras Civiles — Universidad de Santiago de Chile (USACH)
* **Estudiante:** Benjamín Piña
* **Fecha de entrega:** 3 de diciembre de 2026
* **Repositorio Git:** `[COMPLETAR_URL_DE_TU_REPOSITORIO_GITHUB]`
* **Hash de Commit:** `[COMPLETAR_HASH_DE_7_CARACTERES]`

---

## 1. ¿De qué trata este proyecto? (Resumen ejecutivo)

Este repositorio contiene la auditoría, corrección y verificación reproducible del flujo de aprendizaje automático (*pipeline*) aplicado a la predicción de flechas máximas ($\delta$) en vigas rectangulares en voladizo sometidas a cargas puntuales en su extremo libre.

El código original a auditar (`pipeline_para_auditar.py`) cometía graves errores metodológicos de **fuga de información (*data leakage*)**: mezclaba casos de carga pertenecientes a una misma viga entre entrenamiento y prueba, y normalizaba las variables usando estadísticas de todo el conjunto de datos antes de dividirlo. Esto generaba métricas artificialmente optimistas que fallarían al evaluar **estructuras nuevas**.

En esta entrega se corrige completamente el procedimiento, se incorporan pruebas automáticas de integridad (`assert`) y se contrasta el modelo contra la solución física analítica de **Euler–Bernoulli** como línea base (*baseline*).

---

## 2. Inventario de Archivos (¿Qué contiene esta entrega?)

Todos los archivos necesarios para auditar y reproducir los resultados desde cero están incluidos en este paquete:

| Archivo | Rol | Descripción detallada |
| :--- | :--- | :--- |
| `datos_vigas_test08.csv` | **Datos de entrada** | Dataset tabular de **60 filas y 10 columnas**, correspondiente a **12 vigas únicas** (`V000` a `V011`) evaluadas bajo **5 casos de carga** (`C01` a `C05`) cada una. Su columna `origen` indica `sintetico_analitico_con_cortante` (no proviene de simulaciones FEM/MAPDL ni ensayos físicos). |
| `pipeline_para_auditar.py` | **Código defectuoso (referencia)** | Script original proporcionado para auditoría. Contiene fuga de grupos (`beam_id`), escalamiento global previo a la partición y ausencia de conjunto de validación y baseline físico. |
| `pipeline_corregido_test08.py` | **Código corregido (solución)** | Script auditado y ejecutable que separa por grupos (`GroupShuffleSplit` sobre `beam_id`), encapsula `StandardScaler` dentro de un `Pipeline` ajustado solo en `train`, selecciona hiperparámetros en `validation` y evalúa una única vez en `test` frente a Euler–Bernoulli. |
| `salida_control.txt` | **Evidencia de ejecución** | Registro íntegro de la salida estándar (`stdout`) generada al ejecutar `pipeline_corregido_test08.py`. Documenta versiones exactas, particiones disjuntas, métricas en milímetros y la aprobación de todas las aserciones (`assert`). |
| `T08_PinaBenja.tex` | **Fuente del informe** | Código fuente en $\LaTeX$ del informe técnico ejecutivo (2 páginas) con la matriz de riesgos, ecuaciones físicas, tabla de resultados, declaración de uso de IA y bibliografía. |
| `T08_PinaBenja.pdf` | **Informe técnico** | Documento compilado listo para lectura y evaluación. |
| `README.md` | **Guía de trazabilidad** | Este documento con instrucciones paso a paso para reproducir y verificar todo el trabajo. |

---

## 3. Diagnóstico de Errores Corregidos y Referencia Física

### 3.1. Los 4 defectos corregidos en `pipeline_corregido_test08.py`
1. **Fuga por grupos (`beam_id`):** En el código original, `train_test_split` dividía filas al azar; como resultado, 8 de las 12 vigas aparecían simultáneamente en `train` y `test`. En el código corregido se utiliza `GroupShuffleSplit(..., groups=df['beam_id'])` para garantizar **solapamiento = 0** entre vigas de entrenamiento, validación y prueba.
2. **Fuga de preprocesamiento (`StandardScaler`):** El código original aplicaba `StandardScaler().fit_transform(X)` sobre las 60 filas antes de dividir. Ahora el escalador está dentro de `sklearn.pipeline.Pipeline` y aprende su media ($\mu$) y desviación estándar ($\sigma$) **exclusivamente** de `df_train`.
3. **Ausencia de conjunto `validation`:** Se reservó una partición intermedia `validation` (2 vigas = 10 filas) para elegir el hiperparámetro de regularización $\alpha$ de Ridge sin contaminar el conjunto final `test` (2 vigas = 10 filas).
4. **Falta de referencia física (*baseline*):** Se implementó la flecha analítica de Euler–Bernoulli ($\delta_{\text{EB}}$) calculada exclusivamente desde las entradas físicas $(P, L, E, b, h)$ sin tocar la columna objetivo `delta_mm`.

### 3.2. Modelo Físico de Referencia (Euler–Bernoulli)
Para una viga prismática recta en voladizo de sección rectangular ($I = \frac{b h^3}{12}$) bajo carga puntual transversal $P$ en el extremo libre:

$$\delta_{\text{EB, mm}} = 1000 \cdot \frac{P L^3}{3 E I} = 1000 \cdot \frac{4 P L^3}{E b h^3} \quad [\text{mm}]$$

* **Unidades:** $P$ en $[\text{N}]$, $L, b, h$ en $[\text{m}]$, $I$ en $[\text{m}^4]$, $E$ en $[\text{Pa}]$ y $\delta_{\text{EB, mm}}$ en $[\text{mm}]$.
* **Alcance y limitaciones:** Válido para material elástico lineal, pequeñas deformaciones y vigas esbeltas donde la deformación por corte es despreciable. Como el dataset proviene de un modelo analítico sintético con cortante de Timoshenko ($\delta_s = \frac{PL}{\kappa G A}$) más ruido, $\delta_{\text{EB}}$ presenta una desviación esperada cercana al $1\%$ (y pierde validez en vigas cortas de gran peralte, $L/h < 10$).

---

## 4. Guía Paso a Paso para Reproducir la Ejecución (A prueba de fallos)

Puedes reproducir exactamente los resultados de `salida_control.txt` de dos formas: **en tu computador local** o **en la nube con Google Colab (sin instalar nada)**.

### Opción A: Ejecución en Computador Local (Terminal / Consola)
1. **Requisitos previos:** Tener instalado Python 3.10 o superior junto con las librerías científicas estándar:
   ```bash
   pip install pandas numpy scikit-learn