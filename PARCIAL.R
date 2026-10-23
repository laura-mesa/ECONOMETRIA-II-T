# CÓDIGO VAR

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
                  gridExtra)

#---------------
# BASE DE DATOS
#---------------

# Importar la base
datos = read_xlsx("datos_VAR.xlsx")

# Organizarla
datos <-  datos %>% 
  dplyr::select(y,x)

# Transforme la base de datos a ts
# ts(base, start=c(año_comienzo,periodo), end=c(año_final,periodo), frecuency=periodicidad)
series = ts(datos, 
            start=c(1990,1), 
            frequency=4)
## OPCIONAL
#Definir variables
y <- series[,"y"]
x <- series[,"x"]

#---------
# GRÁFICAS
#---------

# En series de tiempo no es como el data.frame que uso series$y, debo usar serie["fila","columna"]

#Grafico plot
par(mfrow = c(1, 2)) #Para separarlos

plot(series[,"y"], 
     main = "Serie de tiempo y",
     xlab = "Tiempo",
     ylab = "Valor",
     col = "royalblue",
     lwd = 2
)
abline(h = 0,
       col = "red",
       lty = 2)
plot(series[,"x"], 
     main = "Serie de tiempo x",
     xlab = "Tiempo",
     ylab = "Valor",
     col = "lightblue",
     lwd = 2
)
abline(h = 0, #linea mitad, grid() para cuadricula
       col = "red",
       lty = 2)

# Grafico autoplot
y_plot = autoplot(series[,"y"], size=1,ts.colour="lightblue", 
                  xlab="",ylab="", main="Variable y")

x_plot = autoplot(x, linewidth=1,ts.colour="royalblue", 
                  xlab="",ylab="", main="Variable x")

x11();grid.arrange(y_plot, x_plot,ncol=2)

#---------------
# ESTACIONARIDAD
#---------------

#Prueba DICKEY-FULLER
# type = "none", Sin constante ni tendencia (Si la serie oscila alrededor de cero)
# type = "drift", Con constante(intercepto) (Si la serie tiene una media distinta de cero pero no parece tener tendencia determinística)
# type = "trend", Con constante y tendencia (Si la gráfica muestra una tendencia creciente o decreciente clara)
# lags = 3 , máximo número de rezagos de las diferencias que se incluirán en la regresión ADF.

adf1= ur.df(x, lags=3, selectlags = "AIC",type="none")
summary(adf1) 

adf2= ur.df(y, lags=3,selectlags = "AIC",type="none")
summary(adf2) 

# interpretación
#Para X
tau_x <- adf1@teststat[1]
cv5_x <- adf1@cval[1, "5pct"]

cat("ADF Statistic:", round(tau_x,3), "\n")
cat("Valor crítico 5%:", cv5_x, "\n")

if(tau_x < cv5_x){
  cat("Se rechaza H0: la serie es estacionaria.\n")
} else {
  cat("No se rechaza H0: la serie tiene raíz unitaria (no estacionaria).\n")
}
#Para Y
tau_y <- adf2@teststat[1]
cv5_y <- adf2@cval[1, "5pct"]

cat("ADF Statistic:", round(tau_y,3), "\n")
cat("Valor crítico 5%:", cv5_y, "\n")

if(tau_y < cv5_y){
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
VARselect(series, lag.max=6,type = "none", season = NULL)
## Tomar el valor más pequeño


# ESTIMACIÓN

VAR_estimado =  VAR(series, p=1, type="none", season=NULL) 
## type, igua ADF
## season=NULL es para dummy o algo así


# Calcular raices para ver estacionardad
## roots() calcula la inversa, hay que dividirlo para que funcione
1/roots(VAR_estimado)

# COEFICIENTES DEL MODELO

## Bcoef y Acoef difererirían si por ejemplo el VAR tuviera términos determínisticos (e.g. constantes, tendencias lineales determínisticas y demás)
## Para visualizar todos los coeficientes 
Bcoef(VAR_estimado)

## Para visualizar solo los coeficientes asosicados a los rezagos del modelo VAR
Acoef(VAR_estimado)
#MAtriz a
a <- Acoef(VAR_estimado)[[1]]


# RESULTADO VAR
summary(VAR_estimado)

# VERIFICACIÓN SUPUESTOS

# Test de no correlación serial 
P.10=serial.test(VAR_estimado, lags.pt = 10, type = "PT.asymptotic"); P.10 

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
arch.test(VAR_estimado, lags.multi = 12, multivariate.only = TRUE) 


# Test de normalidad (Jarque-Bera para series multivariadas)
normality.test(VAR_estimado) 


# PRONÓSTICO


# Pronóstico
predict(VAR_estimado, n.ahead = , ci = 0.95) 

# Gráfica del pronóstico
x11()
autoplot(predict(VAR_estimado, n.ahead =12 , ci = 0.95)) 

#----------------------------------
# Funciones Impulso Respuesta (IRF)
#----------------------------------

# Matrices asociadas a las funciones impulso respuesta 
Phi(VAR_estimado, nstep=12)
a #Multiplicación matrices a %*% a

# Matrices asociadas a las funciones impulso respuesta ortogonalizadas
Psi(VAR_estimado, nstep=10)

#GRAFICAS
#No ortogonalizada
par(mfrow = c(2,2))
plot(irf(VAR_estimado,
         impulse="x",
         response="x",
         ortho=FALSE))
plot(irf(VAR_estimado,
         impulse="x",
         response="y",
         ortho=FALSE))
plot(irf(VAR_estimado,
         impulse="y",
         response="x",
         ortho=FALSE))
plot(irf(VAR_estimado,
         impulse="y",
         response="y",
         ortho=FALSE))

#Grafica ortogonalizadas
par(mfrow = c(2,2))

plot(irf(VAR_estimado,
         impulse = "x",
         response = "x",
         ortho = TRUE))

plot(irf(VAR_estimado,
         impulse = "x",
         response = "y",
         ortho = TRUE))

plot(irf(VAR_estimado,
         impulse = "y",
         response = "x",
         ortho = TRUE))

plot(irf(VAR_estimado,
         impulse = "y",
         response = "y",
         ortho = TRUE))
