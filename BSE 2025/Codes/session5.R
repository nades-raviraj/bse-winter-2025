## Macro-Forecasting: Machine Learning vs. Time series methods
## Practice Session 5
## Andrea Rolando (UPF and BSE)

setwd("~/Desktop/winter school Christian/codes_2025")

## Load libraries
library(tidyverse)
library(lubridate)
library(gridExtra)

# load useful functions
preprocessing_scripts_env <- new.env()    
file.sources = list.files(paste0(getwd(), c("/sourcecode/")), 
                          pattern=".R$", full.names=TRUE, ignore.case=TRUE,
                          recursive = TRUE)
sapply(file.sources, source, preprocessing_scripts_env)
attach(preprocessing_scripts_env, name="sourced_scripts")

## ========================= ARCH/GARCH MODELS =================================
## GARCH(1,1) MODEL ------------------------------------------------------------
## Simulate data
t_max <- 1000
w <- 0.01
alpha <- 0.05
beta <- 0.949

z <- rnorm(t_max)
sigma <- c(1, rep(NA, t_max))
r     <- c(sigma[1]*z[1], rep(NA, t_max))
for (t in 2:(t_max+1)) {
  set.seed(t*212) # for reproducibility
  sigma[t] <- w + alpha*r[t-1] + beta*sigma[t-1]
  r[t]     <- sigma[t]*z[t]
}
r <- r[100:1000]

# plot the simulated series of returns
plot.ts(r)

# plot the squared simulated returns
plot.ts(r^2)

## filter: this function filters the one-step ahead conditional variances given a dataset and GARCH parameters
garch11_filter <- function(data, params){
  # initializations
  omega <- params[1] 
  alpha <- params[2] 
  beta <- params[3]
  T <- length(data)
  sig2 <- numeric(T)
  z <- numeric(T) 
  loglik <- 0
  sig2[1] <- var(data); z[1] <- data[1]/sqrt(sig2[1])
  # for loop calculating one-step-ahead
  for (t in 2:T){
    sig <- omega + alpha * data[t-1]^2 + beta * sig2[t-1]
    sig2[t] <- sig; z[t] <- data[t]/sqrt(sig)
  }
  # loglik
  loglik <- -T/2*log(2*pi) - sum(log(sig2))/2 - sum(data^2/sig2)/2
  return(list(sig2 = sig2, z = z, loglik = loglik))
}

# likelihood: to be optimized wrt the parameters
garch11_objective <- function(data, params) {
  
  #initializations
  omega <- params[1] 
  alpha <- params[2] 
  beta <- params[3]
  T <- length(data)
  sig2 <- garch11_filter(data, params)$sig2
  
  # if-else statement calculating negative loglik
  if (all(is.finite(params)) & omega > 0 & alpha > 0 & beta > 0 & alpha + beta < 1) {
    neg_loglik <- -(-T/2*log(2*pi) - sum(log(sig2))/2 - sum(data^2/sig2)/2)
  } else {
    neg_loglik <- Inf
  }
  return(neg_loglik)
}


## MLE
garch11_mle <- function(data, params) {
  # nlminb function optimizing parameters 
  fit <- nlminb(start = params, objective = garch11_objective, 
                data = data, lower = 0.0001, upper = 1)
  return(param_mle = fit$par)
}

mle <- garch11_mle(r, c(0, 0.1, 0.1)) # the second input are the initial values for optimization

## estimate garch(1,1) using built-in function
library(tseries)
garch_tseries <- garch(r, c(1,1), verbose = FALSE)

tab <- cbind(mle, coef(garch_tseries), c(w, alpha, beta)) 
row.names(tab) <- c("w", "alpha", "beta")
colnames(tab)  <- c("MLE", "tseries::MLE", "True")
tab |> round(3)

## ------------------- ARMA(1,1)-TGARCH(1,1) MODEL -----------------------------
## Simulate data from ARMA(1,1)-TGARCH(1,1) process
# set parameters
t_max <- 1000
c     <- 0
phi   <- 0.85
theta <- -0.1
omega <- 0.01
alpha <- 0.1
beta  <- 0.85
gamma <- 0.05

# simulate
set.seed(123)
z <- rnorm(t_max)
epsilon <- c(0, rep(NA, t_max))
sigma2 <- c(1, rep(NA, t_max))
y     <- c(sigma2[1]*z[1], rep(NA, t_max))
for (t in 2:(t_max+1)) {
  set.seed(t*212) # for reproducibility
  sigma2[t]  <- omega + alpha*y[t-1]^2 + beta*sigma2[t-1] + gamma*y[t-1]^2*(y[t-1]<0)
  epsilon[t] <- sigma2[t]*z[t]
  y[t]       <- c + phi*y[t-1] + theta*epsilon[t-1] + epsilon[t]
}
y <- y[50:t_max]

par(mfrow = c(3,2))
# plot simulated series
plot.ts(y, xlab = "")
# plot simulated series squared
plot.ts(y^2, xlab = "")
# autocorrelation
acf(y, xlab = "")
acf(y^2, xlab = "")
pacf(y, xlab = "")
pacf(y^2, xlab = "")

startparams <- c(0, 0.9, 0, 0.1, 0.1, 0.8, 0.01)
mle <- arma11tgarch11_mle(y, startparams)

tab <- cbind(MLE = mle, 
             true = c(c, phi, theta, omega, alpha, beta, gamma))
row.names(tab) <- c("c", "phi", "theta", "omega", "alpha", "beta", "gamma")
round(tab, 2)

## ------------------ GARCH for Growth-at-Risk estimation ----------------------
## Load data
gdpgrowth <- read.csv("data/GDP.csv")
gdpgrowth <- ts(gdpgrowth[, 2], start = c(1947, 1), freq = 4)

## GDP growth rate
y <- diff(log(gdpgrowth))*sqrt(4)*100

mle_gdpgrowth <- arma11tgarch11_mle(y, startparams)

pred_gdpgrowth   <- arma11tgarch11_predict(mle_params = mle_gdpgrowth, newy = y)

plot_ts(data.frame(GDP_growth = y), date = seq(ym('1947-04'),ym('2023-10'), by = '1 quarter')) +
  geom_line(aes(y=pred_gdpgrowth[,2]), color = "darkred", alpha = 0.5) +
  geom_line(aes(y=pred_gdpgrowth[,3]), color = "darkred", alpha = 0.5) 

## ------------------ Application: Employment-at-Risk --------------------------
## Load data
d_regression <- read_csv("data/d_regression.csv")
y <- d_regression$UNRATE
x <- as.matrix(d_regression[,-c(1,2)])

## train/test split
#  we do not tune the hyperparameters here, so we don't need a 
idx_train <- 1:400
idx_test  <- 401:nrow(d_regression)

## plot fitted values
mle_unempl <- arma11tgarch11_mle(y[idx_train], startparams)
pred_garch <- arma11tgarch11_predict(mle_unempl, newy = y, gaussian = FALSE, probs = c(0.05, 0.8, 0.95))

preds <- pred_garch
plot_ts(select(d_regression,UNRATE), date = d_regression$sasdate) +
  geom_line(aes(y=c(preds[,1]), color = "Predicted mean"),  size = 1.1, alpha = 1) +
  geom_line(aes(y=c(preds[idx_train,3], idx_test*NA)),  size = 1.1, alpha = 0.7, color = "darkgrey") +
  geom_line(aes(y=c(idx_train*NA, preds[idx_test,3]), color = "80%"), size = 1.1, alpha = 0.7) + 
  geom_line(aes(y=c(idx_train*NA, preds[idx_test,4]), color = "95%"), size = 1.1, alpha = 0.7) + 
  labs(subtitle =  paste0("N. observations above predicted EaR out sample: ", 
                          round(100*mean(y[idx_test] > preds[idx_test,4]),1), "% (expected 5%)")) +
  scale_color_manual(values = c("darkred", "red", "steelblue")) +
  theme(legend.position = "bottom",
        legend.title = element_blank())

## ===================== QUANTILE REGRESSION MODELS ============================
# -------------------------- Quantile AR model ---------------------------------
library(quantreg)
q1 <- rq(UNRATE ~ UNRATE_lag1 + UNRATE_lag2 + UNRATE_lag3 + UNRATE_lag12, 
         tau = c(0.5, 0.8, 0.95), data = d_regression[idx_train, -1]) 
summary(q1, se = "boot", R = 1000)

# Making prediction
pred_qar <- predict(q1, newdata = d_regression[,-1])

preds <- pred_qar
plot_ts(select(d_regression,UNRATE), date = d_regression$sasdate) +
  geom_line(aes(y=c(preds[,1]), color = "Predicted median"),  size = 1, alpha = 1) +
  geom_line(aes(y=c(preds[idx_train,2], idx_test*NA)),  size = 1, alpha = 0.7, color = "darkgrey") +
  geom_line(aes(y=c(idx_train*NA, preds[idx_test,2]), color = "80%"), size = 1, alpha = 0.7) + 
  geom_line(aes(y=c(idx_train*NA, preds[idx_test,3]), color = "95%"), size = 1, alpha = 0.7) + 
  labs(subtitle =  paste0("N. observations above predicted EaR out sample: ", 
                          round(100*mean(y[idx_test] > preds[idx_test,3]),1), "% (expected 5%)")) +
  scale_color_manual(values = c("darkred", "red", "steelblue")) +
  theme(legend.position = "bottom",
        legend.title = element_blank())

# ---------------------------- Quantile PCR ------------------------------------
r <- 16
z <- prcomp(x[idx_train,], rank. = r)$x
d_pc <- as.data.frame(cbind(y = y[idx_train], z))

q2 <- rq(y ~ ., tau = c(0.5, 0.8, 0.95), data = d_pc) # note: tau = 0.5 (median) is the default.
summary(q2, se = "boot", R = 1000) # use set.seed(any_number) to lock the random number generation.

# get predictions
z_test    <- prcomp(x[idx_test,], rank. = r)$x
d_pc_test <- as.data.frame(cbind(y = y[idx_test], z_test))
pred_qpcr <- predict(q2, newdata = rbind(d_pc, d_pc_test))

preds <- pred_qpcr
plot_ts(select(d_regression,UNRATE), date = d_regression$sasdate) +
  geom_line(aes(y=c(preds[,1]), color = "Predicted median"),  size = 1, alpha = 1) +
  geom_line(aes(y=c(preds[idx_train,2], idx_test*NA)),  size = 1, alpha = 0.7, color = "darkgrey") +
  geom_line(aes(y=c(idx_train*NA, preds[idx_test,2]), color = "80%"), size = 1, alpha = 0.7) + 
  geom_line(aes(y=c(idx_train*NA, preds[idx_test,3]), color = "95%"), size = 1, alpha = 0.7) + 
  labs(subtitle =  paste0("N. observations above predicted EaR out sample: ", 
                          round(100*mean(y[idx_test] > preds[idx_test,3]),1), "% (expected 5%)")) +
  scale_color_manual(values = c("darkred", "red", "steelblue")) +
  theme(legend.position = "bottom",
        legend.title = element_blank())

# -------------------------- Quantile LASSO ------------------------------------
library(rqPen)

## long computational time, we reduce the number of variable to
## illustrate this method
d_qlasso <- d_regression |> 
  select(ends_with("_lag1"))

x_qlasso <- as.matrix(d_qlasso[,-c(1,2)])

# Fit quantile LASSO regression
q3 <- rq.pen(x_qlasso[idx_train,], y[idx_train],
             penalty = "LASSO", alg = "br",
             tau = c(0.5, 0.8,  0.95))

## Plot coefficients as function of penalization coefficients lambda
par(mfrow = c(2,2))
plot(q3)

## Choose lambda with information criteria 
#  (faster than cross validation but less accurate) 
q3_qic <- rqPen::qic.select(q3)
q3_qic$modelsInfo

## fitted quantiles (in-sample predictions)
pred_qlasso <- predict(q3_qic, newx = x_qlasso)

## percentage of observations violating the 5% quantile
colMeans(y < pred_qlasso) |> round(3)

preds <- pred_qlasso
plot_ts(select(d_regression,UNRATE), date = d_regression$sasdate) +
  geom_line(aes(y=c(preds[,1]), color = "Predicted median"),  size = 1, alpha = 1) +
  geom_line(aes(y=c(preds[idx_train,2], idx_test*NA)),  size = 1, alpha = 0.7, color = "darkgrey") +
  geom_line(aes(y=c(idx_train*NA, preds[idx_test,2]), color = "80%"), size = 1, alpha = 0.7) + 
  geom_line(aes(y=c(idx_train*NA, preds[idx_test,3]), color = "95%"), size = 0.5, alpha = 0.7) + 
  labs(subtitle =  paste0("N. observations above predicted EaR out sample: ", 
                          round(100*mean(y[idx_test] > preds[idx_test,3]),1), "% (expected 5%)")) +
  scale_color_manual(values = c("darkred", "red", "steelblue")) +
  theme(legend.position = "bottom",
        legend.title = element_blank())

# ----------------------- Quantile Neural Net ----------------------------------
library(torch)
tick_loss <- function(pred, true) {
  q1 <- torch_tensor(0.95)
  error1 <- true - pred
  l1 <- torch_max(q1*error1, other = (1.0-q1)*(-error1))
  l1
}

## Convert our input data to matrices and labels to vectors.
## Train
x_train <- x[idx_train,] |> 
  as.matrix() |> 
  torch_tensor(dtype = torch_float(), requires_grad = TRUE)

y_train <- y[idx_train] |> 
  as.matrix() |> 
  torch_tensor(dtype = torch_float(), requires_grad = TRUE)

## Testing
x_test <- x[idx_test, ] |> 
  as.matrix() |> 
  torch_tensor(dtype = torch_float())

y_test <- y[idx_test] |> 
  as.matrix() |> 
  torch_tensor(dtype = torch_float())

## define network architecture
net <- nn_module(
  "class_net",
  
  initialize = function(){ 
    self$linear1 = nn_linear(3049,4)
    self$linear2 = nn_linear(4,1)
  },
  
  forward = function(x){
    x |> 
      self$linear1() |>  
      nnf_hardshrink(lambd = 0.06) |>
      self$linear2() 
  }
)

## Instantiate the model class
model <- net()

## Define loss function and algorithm for numerical optimization
optimizer <- optim_adam(model$parameters, lr = 0.05)

## Model training 
model$train()
epochs <- 2000

# Train the net
for(i in 1:epochs){
  
  # reset gradients
  optimizer$zero_grad()
  
  # get predictions out of current parameters
  y_pred <- model(x_train) 
  
  # compute loss mean((predictions-truth)^2)
  loss <- tick_loss(y_pred, y_train) |> torch_reshape(-1)
  
  # compute gradients using back-propagation (chain rule)
  loss$sum()$backward()
  
  # ADAM step (refined stochastic gradient descent)
  optimizer$step()
  
  
  # Check Training
  if(i %% 100 == 0){
    y_pred_test <- model(x_test)
    loss_test <- tick_loss(y_pred_test, y_test) |> torch_reshape(-1)
    cat("\nEpoch ", i," | Training loss =", loss$sum()$item(), 
        " | Test loss =", loss_test$sum()$item())
  }
}

loss_eval <- tick_loss(model(x_test), y_test) |> torch_reshape(-1)

model$eval() # "prediction mode" ()
pred_nn <- rbind(as.matrix(model(x_train)), 
                 as.matrix(model(x_test)))

## plot employment-at-risk out-sample
plot_ts(select(d_regression,UNRATE), date = d_regression$sasdate) +
  geom_line(aes(y=c(pred_nn[idx_train], idx_test*NA), color = "In sample"), alpha = 0.7, size = 1) +
  geom_line(aes(y=c(idx_train*NA, pred_nn[idx_test]), color = "Out sample"), alpha = 0.7, size = 1) + 
  labs(subtitle =  paste0("N. observations above predicted EaR out sample: ", 
                          round(100*mean(y[idx_test] > pred_nn[idx_test]),1), "% (expected 5%)")) +
  scale_color_manual(values = c("darkgrey", "darkred")) +
  theme(legend.position = "bottom",
        legend.title = element_blank())

## ======== UNCONDITIONAL COVERAGE TEST AND DYNAMIC QUANTILE TEST ==============
# We test the null hypothesis that the proposed estimators for EaR have an indeed 95% coverage using two different tests

coverage_test <- function(y, VaR, p = 0.95) {
  
  ## define objects
  H <- (y<VaR)*1
  n1 <- sum(H)
  n0 <- sum(1-H)
  phat <- mean(H)
  
  ## compute test statistic
  num <- p^n1*(1-p)^n0
  den <- phat^n1*(1-phat)^n0
  stat   <- -2*log(num/den)
  
  ## compute pvalue
  pvalue <- pchisq(stat, df = 1, lower.tail = FALSE)
  
  ## output
  list(
    stat = stat,
    pvalue = pvalue,
    phat = phat
  )
}


dynamicq_test <- function(y, VaR, p = 0.95) {
  
  ## define objects
  H <- (y<VaR)*1
  idx <- 4:length(H)
  X <- cbind(H[idx-1], H[idx-2], H[idx-3])
  H <- H[idx]
  
  beta <- solve(crossprod(X))%*%t(X)%*%(H-rep(p, length(H)))
  
  ## compute stat
  stat <- t(beta)%*%crossprod(X)%*%beta/(p*(1-p))
  pvalue <- pchisq(stat, df = length(beta), lower.tail = FALSE)
  
  ## output
  list(
    stat = stat[1,1],
    pvalue = pvalue[1,1]
  )
}

## unconditional coverage test
# null hypothesis: coverage = 95%
tab1 <- rbind(
  do.call(cbind, coverage_test(y[idx_test], pred_garch[idx_test,4])),
  do.call(cbind, coverage_test(y[idx_test], pred_qar[idx_test,3])),
  do.call(cbind, coverage_test(y[idx_test], pred_qpcr[idx_test,3])),
  do.call(cbind, coverage_test(y[idx_test], pred_qlasso[idx_test,3])),
  do.call(cbind, coverage_test(y[idx_test], pred_nn[idx_test,1]))
) |> round(3)
row.names(tab1) <- c("ARMA-TGARCH", "QAR", "QPCR", "QLASSO", "QNN")
tab1

## Dynamic quantile test
# null hypothesis: violations of EaR are not predictable (no partial autocorrelation)
tab2 <- rbind(
  do.call(cbind, dynamicq_test(y[idx_test], pred_garch[idx_test,4])),
  do.call(cbind, dynamicq_test(y[idx_test], pred_qar[idx_test,3])),
  do.call(cbind, dynamicq_test(y[idx_test], pred_qpcr[idx_test,3])),
  do.call(cbind, dynamicq_test(y[idx_test], pred_qlasso[idx_test,3])),
  do.call(cbind, dynamicq_test(y[idx_test], pred_nn[idx_test,1]))
) |> round(3)
row.names(tab2) <- c("ARMA-TGARCH", "QAR", "QPCR", "QLASSO", "QNN")
tab2


# ------------------- Overall tick loss of the models --------------------------
tab3 <- rbind(
  as.numeric(tick_loss(pred_garch[idx_test], y[idx_test])$sum()),
  as.numeric(tick_loss(pred_qar[idx_test], y[idx_test])$sum()),
  as.numeric(tick_loss(pred_qpcr[idx_test], y[idx_test])$sum()),
  as.numeric(tick_loss(pred_qlasso[idx_test], y[idx_test])$sum()),
  as.numeric(tick_loss(pred_nn[idx_test], y[idx_test])$sum())
)
row.names(tab3) <- c("ARMA-TGARCH", "QAR", "QPCR", "QLASSO", "QNN")
colnames(tab3) <- "Tick loss"
tab3





