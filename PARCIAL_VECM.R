# CÓDIGO VECM

# Nota: Tips practicos en R
## Para limpiar el entorno de trabajo se puede correr: rm(list = ls())
## Para cerrar todas las graficas actualmente abiertas se puede correr: dev.off()
## Para resetear R se puede usar las teclas: Ctrl + Shift + F10

#----------------------------------------

#Para instalar paquetes, PACMA:LOAD LOS INSTALA
# install.packages(c("vars","ggfortify"))

#Para actualizar paquetes
# update.packages("")

#----------
# LIBRERIAS
#----------

pacman::p_load(tidyverse,   # Paquete que incluye ggplot2 y dplyr
               readxl,   # Para leer archivos xlsx
               vars,     # Para usar modelos VAR 
               urca,     # Para realizar pruebas de raíz unitaria
               ggfortify,
               gridExtra,
               tsDyn  # Funcionalidades adicionales para el análisis de series de tiempo
               )

#---------------
# BASE DE DATOS
#---------------

# Importar la base
datos1 = read_xlsx("datos_escenario1_I(1)_no_cointegradas.xlsx")
datos2 = read_xlsx("datos_escenario2_I(1)_cointegradas.xlsx")
datos3 = read_xlsx("datos_escenario3_I(0).xlsx")


# Transforme la base de datos a ts
# ts(base, start=c(año_comienzo,periodo), end=c(año_final,periodo), frecuency=periodicidad)
serie1 = ts(datos_escenario1_I_1_no_cointegradas, 
            start=c(1990,1), 
            frequency=4)
x_1 <- serie1[,"x"]
y_1 <- serie1[,"y"]

#---------
# GRÁFICAS
#---------

# En series de tiempo no es como el data.frame que uso series$y, debo usar serie["fila","columna"]

#Grafico plot
par(mfrow = c(1, 2)) #Para separarlos

plot(serie1[,"y"], 
     main = "Serie de tiempo y",
     xlab = "Tiempo",
     ylab = "Valor",
     col = "royalblue",
     lwd = 2
)

plot(serie1[,"x"], 
     main = "Serie de tiempo x",
     xlab = "Tiempo",
     ylab = "Valor",
     col = "lightblue",
     lwd = 2
)


#---------------
# ESTACIONARIDAD
#---------------

#Prueba DICKEY-FULLER
# type = "none", Sin constante ni tendencia (Si la serie oscila alrededor de cero)
# type = "drift", Con constante(intercepto) (Si la serie tiene una media distinta de cero pero no parece tener tendencia determinística)
# type = "trend", Con constante y tendencia (Si la gráfica muestra una tendencia creciente o decreciente clara)
# lags = 3 , máximo número de rezagos de las diferencias que se incluirán en la regresión ADF.

adf1= ur.df(x_1, lags=3, selectlags = "AIC",type="none")
summary(adf1) 

adf2= ur.df(y_1, lags=3,selectlags = "AIC",type="none")
summary(adf2) 

# interpretación
#Para X
tau_x1 <- adf1@teststat[1]
cv5_x1 <- adf1@cval[1, "5pct"]

cat("ADF Statistic:", round(tau_x1,3), "\n")
cat("Valor crítico 5%:", cv5_x1, "\n")

if(tau_x1 < cv5_x1){
  cat("Se rechaza H0: la serie es estacionaria.\n")
} else {
  cat("No se rechaza H0: la serie tiene raíz unitaria (no estacionaria).\n")
}
#Para Y
tau_y1 <- adf2@teststat[1]
cv5_y1 <- adf2@cval[1, "5pct"]

cat("ADF Statistic:", round(tau_y1,3), "\n")
cat("Valor crítico 5%:", cv5_y1, "\n")

if(tau_y1 < cv5_y1){
  cat("Se rechaza H0: la serie es estacionaria.\n")
} else {
  cat("No se rechaza H0: la serie tiene raíz unitaria (no estacionaria).\n")
}

#----------------------------------------------------

#
# BOX JENKINS SERIES MULTIVARIADAS
#

# IDENTIFICACIÓN

# Selección de rezagos para un VAR
VARselect(serie1, lag.max=6,type = "none", season = NULL)
## Tomar el valor más pequeño


# ESTIMACIÓN

VAR_estimado1 =  VAR(serie1, p=2, type="none", season=NULL) 
## type, igua ADF
## season=NULL es para dummy o algo así

# RESULTADO VAR
summary(VAR_estimado1)

# VERIFICACIÓN SUPUESTOS

# Test de no correlación serial 
P.10=serial.test(VAR_estimado1, lags.pt = 10, type = "PT.asymptotic"); P.10 

## interpretacion
cat(
  "Prueba Portmanteau (10 rezagos)\n",
  "Chi-cuadrado =", round(P.10$serial$statistic, 3), "\n",
  "p-value =", round(P.10$serial$p.value, 4), "\n"
)
if(P.10$serial$p.value > 0.05){
  cat("No tiene autocorrelación serial.\n")
} else {
  cat("El VAR presenta autocorrelación en los residuos.\n")
}


# Test de heterocedasticidad
arch.test(VAR_estimado1, lags.multi = 12, multivariate.only = TRUE) 


# Test de normalidad (Jarque-Bera para series multivariadas)
normality.test(VAR_estimado1) 

#####
# 1.2.4 Escenario 1: Realización del Test de Johansen, para determinar el rango de la matriz Pi ----


# Criterio del valor propio máximo
test_valor_propio_maximo1 = ca.jo( serie1, ecdet ="const" , type = "eigen", K =2 , spec = "transitory")
summary(test_valor_propio_maximo1) 

# Criterio de la traza 
test_traza = ca.jo( serie1, ecdet ="const" , type = "trace", K =2 , spec = "transitory")
summary(test_traza) 

# 1.2.5 Escenario 1: Dado que las series son I(1) y no están cointegradas, se estima un modelo VAR(1) en diferencias ----

# Estimación del modelo VAR(1) en diferencias
VAR_diff_estimado1 = VAR(diff(serie1), p=1, type="none", season=NULL)  

# Resumen completo de los resultados de la estimación del VAR(1) en diferencias
summary(VAR_diff_estimado1)

# Validación de supuestos del modelo VAR(1) en diferencias

# Test de no correlación serial 
P.10=serial.test(VAR_diff_estimado1, lags.pt = 10, type = "PT.asymptotic"); P.10 

# Test de heterocedasticidad
arch.test(VAR_diff_estimado1, lags.multi = 12, multivariate.only = TRUE) 

# Test de normalidad (Jarque-Bera para series multivariadas)
normality.test(VAR_diff_estimado1) 

# 1.2.6 Escenario 1: Pronósticos del modelo VAR(1) en diferencias ----


pronosticos_escenarios1 = predict(VAR_diff_estimado1, n.ahead=12, boots = T); pronosticos_escenarios1
x11(); plot(pronosticos_escenarios1)

# 1.2.7 Escenario 1: Funciones Impulso Respuesta (IRF) ----

# Matrices asociadas a las funciones impulso respuesta
Phi(VAR_diff_estimado1, nstep=10)

# Matrices asociadas a las funciones impulso respuesta ortogonalizadas
Psi(VAR_diff_estimado1, nstep=10)

#----------------------------------
# Funciones Impulso Respuesta (IRF)
#----------------------------------

#GRAFICAS
#No ortogonalizada
par(mfrow = c(2,2))
plot(irf(VAR_diff_estimado1,
         impulse="x",
         response="x",
         ortho=FALSE))
plot(irf(VAR_diff_estimado1,
         impulse="x",
         response="y",
         ortho=FALSE))
plot(irf(VAR_diff_estimado1,
         impulse="y",
         response="x",
         ortho=FALSE))
plot(irf(VAR_diff_estimado1,
         impulse="y",
         response="y",
         ortho=FALSE))

#Grafica ortogonalizadas
par(mfrow = c(2,2))

plot(irf(VAR_diff_estimado1,
         impulse = "x",
         response = "x",
         ortho = TRUE))

plot(irf(VAR_diff_estimado1,
         impulse = "x",
         response = "y",
         ortho = TRUE))

plot(irf(VAR_diff_estimado1,
         impulse = "y",
         response = "x",
         ortho = TRUE))

plot(irf(VAR_diff_estimado1,
         impulse = "y",
         response = "y",
         ortho = TRUE))
#-------------------------------------------------------------------------
# ESCENARIO 2

# Transforme la base de datos a ts
# ts(base, start=c(año_comienzo,periodo), end=c(año_final,periodo), frecuency=periodicidad)
serie2 = ts(datos2, 
            start=c(1990,1), 
            frequency=4)
x_2 <- serie2[,"x"]
y_2 <- serie2[,"y"]

#---------
# GRÁFICAS
#---------

# En series de tiempo no es como el data.frame que uso series$y, debo usar serie["fila","columna"]

#Grafico plot
par(mfrow = c(1, 2)) #Para separarlos

plot(serie2[,"y"], 
     main = "Serie de tiempo y",
     xlab = "Tiempo",
     ylab = "Valor",
     col = "royalblue",
     lwd = 2
)

plot(serie2[,"x"], 
     main = "Serie de tiempo x",
     xlab = "Tiempo",
     ylab = "Valor",
     col = "lightblue",
     lwd = 2
)


#---------------
# ESTACIONARIDAD
#---------------

#Prueba DICKEY-FULLER
# type = "none", Sin constante ni tendencia (Si la serie oscila alrededor de cero)
# type = "drift", Con constante(intercepto) (Si la serie tiene una media distinta de cero pero no parece tener tendencia determinística)
# type = "trend", Con constante y tendencia (Si la gráfica muestra una tendencia creciente o decreciente clara)
# lags = 3 , máximo número de rezagos de las diferencias que se incluirán en la regresión ADF.

adf1_2= ur.df(x_2, lags=3, selectlags = "AIC",type="none")
summary(adf1) 

adf2_2= ur.df(y_2, lags=3,selectlags = "AIC",type="none")
summary(adf2) 

# interpretación
#Para X
tau_x2 <- adf1_2@teststat[1]
cv5_x2 <- adf1_2@cval[1, "5pct"]

cat("ADF Statistic:", round(tau_x2,3), "\n")
cat("Valor crítico 5%:", cv5_x2, "\n")

if(tau_x2 < cv5_x2){
  cat("Se rechaza H0: la serie es estacionaria.\n")
} else {
  cat("No se rechaza H0: la serie tiene raíz unitaria (no estacionaria).\n")
}
#Para Y
tau_y2 <- adf2_2@teststat[1]
cv5_y2 <- adf2_2@cval[1, "5pct"]

cat("ADF Statistic:", round(tau_y2,3), "\n")
cat("Valor crítico 5%:", cv5_y2, "\n")

if(tau_y2 < cv5_y2){
  cat("Se rechaza H0: la serie es estacionaria.\n")
} else {
  cat("No se rechaza H0: la serie tiene raíz unitaria (no estacionaria).\n")
}
# 1.2 Escenario 2: Identificación del número de rezagos apropiado p del VAR(p) y de su reparametrización VECM(p-1) -----------------------

# 1.2.1 Escenario 2: Identificación del número de rezagos apropiado p del VAR(p) ----


# Selección de rezagos para un VAR
VARselect(serie2, lag.max=6,type = "none", season = NULL)


# 1.2.2 Escenario 2: Estimación del modelo VAR ----


# Nota: La razón por la que se estima el modelo VAR(p), se debe a que sus errores, si se escogió el rezago correcto del VAR, serán ruido blanco, 
#       Independientemente de si las series del VAR son I(0) o I(1)
#       Los errores del VAR(p) serán exactamente los mismos que los de su reparametrización en forma de un VECM(p-1), por lo que si los residuales
#       del modelo VAR que se estimará satisfacen los supuestos del modelo, entonces los residuales del VECM(p-1) también lo harán. 
VAR_estimado2 =  VAR(serie2, p=2, type="none", season=NULL) 

# Resumen completo de los resultados de la estimación del VAR
summary(VAR_estimado2)

# 1.2.3 Escenario 2: Validación de supuestos del modelo ----


# Test de no correlación serial 
P.10=serial.test(VAR_estimado2, lags.pt = 10, type = "PT.asymptotic"); P.10 

# Test de heterocedasticidad
arch.test(VAR_estimado2, lags.multi = 12, multivariate.only = TRUE) 

# Test de normalidad (Jarque-Bera para series multivariadas)
normality.test(VAR_estimado2) 

# 1.2.4 Escenario 2: Realización del Test de Johansen, para determinar el rango de la matriz Pi ----


# Criterio del valor propio máximo
test_valor_propio_maximo = ca.jo(serie2, ecdet ="const" , type ="eigen" , K =2 , spec = "transitory")
summary(test_valor_propio_maximo) 

# Criterio de la traza 
test_traza = ca.jo(serie2, ecdet ="const" , type ="trace" , K =2 , spec = "transitory")
summary(test_traza) 

# 1.2.5 Escenario 2: Dado que las series son I(1) y están cointegradas, se estima un modelo VECM(1) ----

# Se estima el modelo VECM. Para estimar el modelo puede proveer ya sea el resultado del test de Johansen 
# obtenido por la prueba del valor propio máximo o por la prueba de la traza. Acá estamos usando
# el resultado obtenido por la prueba del valor propio
VECM_escenario2 = cajorls(test_valor_propio_maximo, r=1); VECM_escenario2

# Vector de cointegración normalizado
coefB(VECM_escenario2)

# Coeficientes de velocidad de ajuste
coefA(VECM_escenario2)

# 1.2.6 Escenario 2: Reparametrización del VECM como un VAR en niveles ----

# Para la reparametrización del VECM(1) en un VAR(2) en niveles. Para realizar la reparametrización 
# al modelo VAR puede proveer ya sea el resultado del test de Johansen 
# obtenido por la prueba del valor propio máximo o por la prueba de la traza. Acá estamos usando
# el resultado obtenido por la prueba del valor propio
VAR_reparametrizado_escenario2 = vec2var(test_valor_propio_maximo, r = 1) 

# Validación de supuestos del modelo VAR(2) reparametrizado 

# Test de no correlación serial 
P.10=serial.test(VAR_reparametrizado_escenario2, lags.pt = 10, type = "PT.asymptotic"); P.10 

# Test de heterocedasticidad
arch.test(VAR_reparametrizado_escenario2, lags.multi = 12, multivariate.only = TRUE) 

# Test de normalidad (Jarque-Bera para series multivariadas)
normality.test(VAR_reparametrizado_escenario2) 

# 1.2.7 Escenario 2: Pronósticos del modelo VAR(2) reparametrizado ----


pronosticos_escenarios2 = predict(VAR_reparametrizado_escenario2, n.ahead=12, boots = T); pronosticos_escenarios2
x11(); plot(pronosticos_escenarios2)

# 1.2.8 Escenario 2: Funciones Impulso Respuesta (IRF) ----

# Matrices asociadas a las funciones impulso respuesta
Phi(VAR_reparametrizado_escenario2, nstep=10)

# Matrices asociadas a las funciones impulso respuesta ortogonalizadas
Psi(VAR_reparametrizado_escenario2, nstep=10)


#----------------------------------
# Funciones Impulso Respuesta (IRF)
#----------------------------------

#GRAFICAS
#No ortogonalizada
par(mfrow = c(2,2))
plot(irf(VAR_reparametrizado_escenario2,
         impulse="x",
         response="x",
         ortho=FALSE))
plot(irf(VAR_reparametrizado_escenario2,
         impulse="x",
         response="y",
         ortho=FALSE))
plot(irf(VAR_reparametrizado_escenario2,
         impulse="y",
         response="x",
         ortho=FALSE))
plot(irf(VAR_reparametrizado_escenario2,
         impulse="y",
         response="y",
         ortho=FALSE))

#Grafica ortogonalizadas
par(mfrow = c(2,2))

plot(irf(VAR_reparametrizado_escenario2,
         impulse = "x",
         response = "x",
         ortho = TRUE))

plot(irf(VAR_reparametrizado_escenario2,
         impulse = "x",
         response = "y",
         ortho = TRUE))

plot(irf(VAR_reparametrizado_escenario2,
         impulse = "y",
         response = "x",
         ortho = TRUE))

plot(irf(VAR_reparametrizado_escenario2,
         impulse = "y",
         response = "y",
         ortho = TRUE))

