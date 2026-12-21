![Logo](https://github.com/laura-mesa/ECONOMETRIA-II-T/blob/main/Deuda_Col_econometria2.png?raw=true)
<br>
<br>
<br>
# Evolución de la deuda en Colombia, 2001-2024

Proyecto del curso de Econometría II que modela y pronostica el saldo mensual de la deuda bruta del Gobierno Nacional Central (GNC) de Colombia con la metodología Box-Jenkins. Se identifica, estima y valida un modelo ARIMA sobre el logaritmo de la serie, y con él se pronostican los doce meses siguientes al último dato. El póster de arriba resume los resultados; este documento describe la base de datos y el código que los produce.

**Autores:** Laura Mesa, Juan Roldan y Apostol Fuentes.


## La base de datos

### Fuente y estructura

`datos/DEUDA.xlsx` es un extracto de la hoja «Saldos» del archivo *Histórico Total Actualizado Junio2024*, que el Ministerio de Hacienda y Crédito Público publica en la sección [Perfil de deuda](https://www.minhacienda.gov.co/web/portal/deuda-publica/perfil-de-deuda). Registra el saldo de la deuda bruta del GNC al cierre de cada mes, desde junio de 2001 hasta junio de 2024: 277 observaciones mensuales consecutivas, sin valores faltantes. Las tres primeras filas son encabezados (título, unidad y nombre de la columna) y los datos empiezan en la fila 4.

| Columnas | Variables | Unidad |
|---|---|---|
| A | Corte a (fecha del saldo) | Fecha |
| B, C, D | Deuda interna, externa y total | Millones de pesos (COP) |
| E, F, G | Deuda interna, externa y total | Millones de dólares (USD) |
| H, I | Participación de la deuda interna y de la externa | % de la deuda total |

La deuda externa en pesos (columna C) equivale al saldo en dólares (columna F) valorado con la tasa de cambio de cada cierre. La deuda total en pesos (columna D, igual a B + C) es la serie que se modela.

### Qué muestran los datos

La deuda total pasó de 73.1 billones de pesos en junio de 2001 a 948.0 billones en junio de 2024. Se multiplicó por 13 en 23 años, lo que equivale a un crecimiento promedio de 11.8 % anual, o 0.93 % mensual en logaritmos.

En dólares el aumento es menor (de 31 793 a 228 546 millones), porque la tasa de cambio pasó de 2298 a 4148 pesos por dólar. Por eso la serie en pesos sigue de cerca al dólar: en marzo de 2020 subió 5.9 % mientras el dólar subía 15.9 %, y en 2023 cayó 0.8 % por la revaluación del peso, aunque la deuda externa en dólares creció.

La composición también cambió: la deuda interna pasó de representar el 48.7 % del total en 2001 al 65.2 % en 2024, con un máximo de 73.3 % en julio de 2014.

### Calidad de los datos

La identidad total = interna + externa se cumple en todos los meses, salvo diferencias menores al 1 % en tres meses, heredadas de la fuente. Algunas fechas de la columna A están registradas como primer día del mes, pero el código no usa esa columna: reconstruye el índice de fechas, lo cual es válido porque las filas son meses consecutivos.

## El código: `codigo/DEUDA.py`


### 0. Carga y limpieza

Construye la ruta a `datos/DEUDA.xlsx` a partir de la ubicación del script, así que no depende de la carpeta desde la que se ejecute. Lee el Excel sin encabezados (`skiprows=3`), toma la columna D y le asigna fechas mensuales desde junio de 2001 con `pd.date_range(freq="MS")`. En el código la variable se llama `deuda_externa`, pero contiene la deuda **total** en millones de pesos.

### 1. Identificación del modelo

1. **Análisis gráfico:** grafica la serie y su FAC y FACP con 48 rezagos y bandas de ±1.96/√T. La FAC decae lentamente, señal de que la serie no es estacionaria.
2. **Varianza:** la prueba ARCH con 12 rezagos rechaza la varianza constante (p < 0.001), lo que motiva tomar logaritmos. Repetida sobre el logaritmo, sigue rechazando.
3. **Raíz unitaria:** la prueba ADF con constante y tendencia sobre el logaritmo da −1.12 (p = 0.925), así que no se rechaza la raíz unitaria. Sobre la primera diferencia del logaritmo, que es la tasa de crecimiento mensual, la ADF da −9.95 (p < 0.001): la serie diferenciada es estacionaria y d = 1.
4. **Órdenes p y q:** en la FAC y la FACP de la serie diferenciada los rezagos 1 y 2 quedan en el límite de las bandas, y no hay picos en los rezagos 12, 24 y 36, de modo que no hay estacionalidad.
5. **Comparación de candidatos:** estima cinco modelos con deriva (`trend="t"`) y reúne en una tabla sus coeficientes, errores estándar, AIC, BIC y los p-valores de Ljung-Box (4, 8 y 12 rezagos), ARCH y Jarque-Bera sobre los residuos. La tabla se imprime en consola y se dibuja como imagen de publicación con matplotlib.

| Modelo | AIC | BIC | ¿Todos los coeficientes significativos al 5 %? |
|---|---|---|---|
| ARIMA(1,1,0) | −1462.4 | **−1451.5** | Sí |
| ARIMA(2,1,0) | −1464.6 | −1450.1 | Sí |
| ARIMA(1,1,2) | **−1464.7** | −1446.6 | No |
| ARIMA(2,1,2) | −1462.8 | −1441.1 | No |
| ARIMA(2,1,3) | −1460.8 | −1435.4 | No |

Se elige el **ARIMA(1,1,0) con deriva**: tiene el menor BIC, todos sus coeficientes son significativos y sus residuos no muestran autocorrelación. El ARIMA(2,1,0) tiene un AIC algo menor, pero añade un parámetro.

### 2. Estimación

El modelo final se estima por máxima verosimilitud con las 277 observaciones:

$$\Delta \ln D_t - 0.0093 = -0.138\,(\Delta \ln D_{t-1} - 0.0093) + \varepsilon_t, \qquad \hat\sigma_\varepsilon = 0.017$$

- **Deriva (0.0093, `x1` en statsmodels):** es el crecimiento mensual promedio de la deuda, cerca de 0.93 %. Con `trend="t"` y d = 1, statsmodels reporta la media de la serie diferenciada; el intercepto equivalente es 0.0106.
- **AR(1) = −0.138 (p = 0.015):** un mes con crecimiento por encima del promedio suele ir seguido de uno un poco por debajo.

### 3. Verificación de supuestos

El script grafica los residuos, su FAC y FACP y un histograma con la densidad normal superpuesta, y aplica tres pruebas:

| Prueba | Hipótesis nula | p-valor | Resultado |
|---|---|---|---|
| Ljung-Box (4, 8 y 12 rezagos) | No hay autocorrelación | 0.122, 0.292 y 0.634 | Ruido blanco |
| ARCH (12 rezagos) | Varianza constante | 0.269 | Sin heterocedasticidad |
| Jarque-Bera | Normalidad | 0.020 | No normales |

Los residuos son casi simétricos (asimetría de −0.02), pero su curtosis de 3.83 indica colas más pesadas que las de una normal, así que los intervalos del pronóstico deben leerse con cautela.

### 4. Pronóstico

- **Evaluación fuera de muestra:** reestima el modelo con los datos hasta junio de 2023, pronostica los doce meses siguientes y los compara con los datos reales en pesos, tras deshacer el logaritmo con `exp()`. El error porcentual absoluto medio (MAPE) es de 3.91 %.
- **Pronóstico final:** con toda la muestra proyecta doce meses con intervalos de confianza del 95 %. La deuda pasaría de 953.2 billones en julio de 2024 a 1056.0 billones en junio de 2025 (IC 95 %: 953.6 a 1169.5), y superaría los 1000 billones en enero de 2025.



## Limitaciones

- Es un modelo univariado: extrapola la tendencia histórica sin incorporar el déficit fiscal, la tasa de cambio ni las tasas de interés.
- La serie es nominal y en pesos, así que mezcla el endeudamiento nuevo con el efecto de la tasa de cambio sobre la deuda externa.
- Como los residuos no son normales, los intervalos de confianza son aproximados.
