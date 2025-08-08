## Macro-Forecasting: Machine Learning vs. Time series methods
## Practice Session 2
## Andrea Rolando (UPF and BSE)

setwd("~/Desktop/winter school Christian/codes_2025")

# Load libraries
library(tidyverse)
library(lubridate)
library(gridExtra)
library(kableExtra)
library(glmnet)

# load useful functions
preprocessing_scripts_env <- new.env()    
file.sources = list.files(paste0(getwd(), c("/sourcecode/")), 
                          pattern=".R$", full.names=TRUE, ignore.case=TRUE,
                          recursive = TRUE)
sapply(file.sources, source, preprocessing_scripts_env)
attach(preprocessing_scripts_env, name="sourced_scripts")

# policy-relevant variables
target_variables <- c("UNRATE", "W875RX1", "GS10", 
                      "CPIAUCSL", "WPSFD49207", "PAYEMS", 
                      "HOUST", "INDPRO", "M2SL", "SP500")

# =================== PENALIZED REGRESSION METHODS =============================
# Example of big data: adding lags and polynomial terms to Fred MD database
# Load data
fredmd <- read_csv("data/current.csv") |> 
  rename(SP500 = `S&P 500`)
d <- preprocess_fredmd(fredmd, startdate = "1959-01-01")

# add 12 months of lags
d_lag <- add_lags(d, maxlag = 12)

# add squared terms
x_lag2 <- d_lag[,-1]^2 |> 
  rename_with(~ paste0(.x, "_squared", recycle0 = TRUE))
d_lag2 <- cbind(d_lag, x_lag2)

# print dimensions
dim(d_lag2)

# OLS regression: too many variables
d_regression <- d_lag2 |> 
  select(UNRATE, contains("_lag")) |> 
  scale() |> 
  as_tibble()

# Wrong approach:
ols_wrong <- lm(UNRATE ~ ., data = d_regression)
coef(ols_wrong)

# First possible fix: pre selection of regressors
d_regression_ols <- d_lag2 |> 
  select(sasdate, starts_with(target_variables)) |> 
  select(UNRATE, contains("_lag")) |> 
  scale() |> 
  as_tibble()

fit_ols <- lm(UNRATE ~ ., data = d_regression_ols)
coef(fit_ols)
summary(fit_ols)

# Other approaches (data driven): penalized regression methods
# -------------------------- RIDGE----------------------------------------------
fit_ridge <- glmnet(x = select(d_regression, -UNRATE),
                    y = d_regression$UNRATE,
                    family = "gaussian",
                    alpha = 0)

# show the proportion of coefficients that are exactly 0 in Ridge model
mean(coef(fit_ridge) == 0)

# show shrinkage as function of lambda
names_regressors <- row.names(fit_ridge$beta)
lambda_values    <- fit_ridge$lambda
fit_ridge$beta |> 
  as.matrix() |> 
  as_tibble() |> 
  mutate(group = names_regressors) |> 
  pivot_longer(-group, names_to = "lambda", values_to = "beta") |> 
  mutate(lambda = rep(fit_ridge$lambda, times = ncol(d_regression)-1)) |> 
  slice_head(n = 20000) |> 
  ggplot(aes(x = lambda, y = beta, color = as.factor(group))) +
  geom_line(alpha = 0.8, show.legend = FALSE) +
  geom_abline(intercept = 0, slope = 0, size = 1) +
  scale_x_log10() +
  theme_minimal()

# predict for all the values of lambda
newx <- as.matrix(select(d_regression[nrow(d_regression),], -UNRATE))
predict(fit_ridge, newx = newx)

# ------------------------------- LASSO ----------------------------------------
fit_lasso <- glmnet(x = select(d_regression, -UNRATE),
                    y = d_regression$UNRATE,
                    family = "gaussian", 
                    alpha = 1)

# show the proportion of coefficients that are exactly 0 in the Lasso model
mean(coef(fit_lasso) == 0)

# show shrinkage as a function of lambda
names_regressors <- row.names(fit_lasso$beta)
lambda_values    <- fit_lasso$lambda
fit_lasso$beta |> 
  as.matrix() |> 
  as_tibble() |> 
  mutate(group = names_regressors) |> 
  pivot_longer(-group, names_to = "lambda", values_to = "beta") |> 
  mutate(lambda = rep(fit_lasso$lambda, times = ncol(d_regression)-1)) |> 
  slice_head(n = 50000) |> 
  ggplot(aes(x = lambda, y = beta, color = as.factor(group))) +
  geom_line(alpha = 0.8, show.legend = FALSE) +
  geom_abline(intercept = 0, slope = 0, size = 1) +
  scale_x_log10() +
  theme_minimal()

# predict for all the values of lambda
newx <- as.matrix(select(d_regression[nrow(d_regression),], -UNRATE))
predict(fit_lasso, newx = newx)

# COMPARISON Ridge-Lasso-smallDatasetOLS
# fit on same data
fit_ridge <- glmnet(x = select(d_regression_ols, -UNRATE),
                    y = d_regression$UNRATE,
                    family = "gaussian",
                    alpha = 0)
fit_lasso <- glmnet(x = select(d_regression_ols, -UNRATE),
                    y = d_regression$UNRATE,
                    family = "gaussian")

# plot
ticks <- 1:length(coef(fit_ols))

df <- data.frame(
  Variable = ticks,
  OLS = coef(fit_ols),
  LASSO = coef(fit_lasso)[,50],
  Ridge = coef(fit_ridge)[,50]
) |> 
  pivot_longer(-Variable, names_to = "Model", values_to = "values") |> 
  mutate(values = if_else(abs(values)>0.1, sign(values)*0.1, values))

ggplot(df, aes(x = Variable, xend = Variable, y = 0, yend = values, 
               color = Model, alpha = Model)) +
  geom_segment(size = 0.7) +
  geom_abline(intercept = 0, slope = 0) +
  ylim(-0.1, 0.1) +
  labs(x = "Variable", y = "Estimated coefficient") +
  theme_minimal() +
  theme(legend.position = "bottom", panel.grid.minor = element_blank()) +
  scale_color_manual(values = c("OLS" = "lightgrey", 
                                "LASSO" = "black", 
                                "Ridge" = "blue")) +
  scale_alpha_manual(values = c("OLS" = 0.4, 
                                "LASSO" = 0.8, 
                                "Ridge" = 0.8)) 

# ----------------- Principal Components Regression (PCR) ----------------------
target <- "UNRATE"

target_idx <- which(colnames(d) == target)
## get the target
y <- d[,target_idx] |> pull() 
## get the principal components of the other variables
x <- d[,-c(1,target_idx)]
eigen_list <- prcomp(x, center=FALSE)
f <- eigen_list$x[,1:8] 

## define the dataframes 
d_pcr <- as.data.frame(cbind(
  y = y[2:length(y)], 
  y_lag =  y[1:(length(y)-1)],  
  f[1:(nrow(f)-1),]))

## fit pcr
fit_pcr <- lm(y ~ ., data = d_pcr)
summary(fit_pcr)

# --------------------  TS Cross Validation ------------------------------------
# Example of CV applied to time series setting for selecting the optimal ARMA(p,q) model for forecasting unemployment rate (p,q \in {1,2,3})
ndev <- 10
grid <- expand.grid(list(p=1:3, integration = 0, q = 1:3))
error_mat <- matrix(rep(NA, ndev*nrow(grid)), ndev, nrow(grid))
for (v in 1:nrow(grid)) {
  cat("\nGrid point", v, " of ", nrow(grid), "\n")
  param <- unlist(grid[v,])
  for (i in 1:ndev) {
    cat("\rIteration", i, " of ", ndev)
    unrate_train <- preprocess_fredmd(fredmd[1:(401+i-1), ], verbose = FALSE)$UNRATE 
    unrate_test  <- preprocess_fredmd(fredmd[1:(402+i-1), ], verbose = FALSE)$UNRATE
    unrate_test  <- unrate_test[length(unrate_test)]
    fit_arima    <- arima(unrate_train, order = param)
    error_mat[i,v]   <- unrate_test - predict(fit_arima)$pred[1]
  }
}

param_idx <- sqrt(colMeans(error_mat^2)) |> which.min()
grid[param_idx,]

## ======================== FORECAST EVALUATION ================================
# TS CROSS VALIDATION
# - start from initial window
# - estimate model for each parameter in the grid
# - get forecast
# - compute forecast error for each parameter in the grid
# - repeat procedure (eventually avoiding re-estimation of the model)

# FORECAST EVALUATION
# - make all the procedure work in parallel
# - wrap in a function that takes as input forecaster, horizon, and how many steps to skip for reestimation

ridge_horizon1 <- forecast_evaluation_fredmd(ridge,
                                             horizon = 1,
                                             target = target_variables,
                                             num_cores = 7,
                                             fredmd = fredmd, 
                                             window_size = 648) # up to 2012-12-01

lasso_horizon1 <- forecast_evaluation_fredmd(lasso,
                                             horizon = 1,
                                             target = target_variables,
                                             num_cores = 7,
                                             fredmd = fredmd, 
                                             window_size = 648) # up to 2012-12-01

pcr_horizon1 <- forecast_evaluation_fredmd(forecaster = pcr, 
                                           n_eig = 6,
                                           tune = FALSE, # time constraint!
                                           horizon = 1,
                                           fredmd = fredmd,
                                           target = target_variables,
                                           window_size = 648,
                                           num_cores = 7,
                                           verbose = TRUE)

ar1_horizon1 <- forecast_evaluation_fredmd(forecaster = ar1_benchmark, 
                                           horizon = 1,
                                           fredmd = fredmd,
                                           target = target_variables,
                                           window_size = 648,
                                           num_cores = 7)

# collecting the results of the forecasts: 
rmse_table <- get_rmse_table(pcr_horizon1, exclude_covid = TRUE, column_name = "PCR") |>
  left_join(get_rmse_table(lasso_horizon1, exclude_covid = TRUE, column_name = "LASSO")) |> 
  left_join(get_rmse_table(ridge_horizon1, exclude_covid = TRUE, column_name = "Ridge")) 

rmse_table |> 
  kable(format = "html", 
        caption = paste0("Relative RMSE for ",
                         pcr_horizon1$parameters$horizon, 
                         "-step forecasts. Benchmark model: AR(1). 
                         Initial size of the expanding window: ",
                         pcr_horizon1$parameters$window_size, 
                         ". Pseudo real-time evaluation.",
                         "\nSignificance levels of the Diebold-Mariano test: 
                         '\\*\\*\\*' p < 0.001, 
                         '\\*\\*' p < 0.01,
                         '\\*' p < 0.05,
                         '.' p < 0.1"), 
        digits = 4,
        escape = FALSE) |> 
  # kable(format = "latex", digits = 4)
  kable_classic()

# Visual inspection of the results
# INDPRO logdiff forecasts
plot_ts(data.frame(INDPRO_logdiff = lasso_horizon1$ground_truth$INDPRO), 
        date = lasso_horizon1$ground_truth$sasdate) +
  geom_line(aes(y = lasso_horizon1$forecasts$INDPRO), col = "darkred") +
  geom_line(aes(y = ridge_horizon1$forecasts$INDPRO), col = "darkgreen") +
  geom_line(aes(y = pcr_horizon1$forecasts$INDPRO), col = "steelblue") +
  geom_line(aes(y = ar1_horizon1$forecasts$INDPRO), col = "darkgrey")

# UNRATE change forecasts
plot_ts(data.frame(UNRATE_change = lasso_horizon1$ground_truth$UNRATE), 
        date = lasso_horizon1$ground_truth$sasdate) +
  geom_line(aes(y = lasso_horizon1$forecasts$UNRATE), col = "darkred") +
  geom_line(aes(y = ridge_horizon1$forecasts$UNRATE), col = "darkgreen") +
  geom_line(aes(y = pcr_horizon1$forecasts$UNRATE), col = "steelblue") +
  geom_line(aes(y = ar1_horizon1$forecasts$UNRATE), col = "darkgrey")

# Cumulated forecast errors for consumer price index logdiff2
tibble(
  date  = ar1_horizon1$forecast_errors$sasdate,
  lasso = cumsum(abs(lasso_horizon1$forecast_errors$CPIAUCSL)),
  ridge = cumsum(abs(ridge_horizon1$forecast_errors$CPIAUCSL)),
  pcr   = cumsum(abs(pcr_horizon1$forecast_errors$CPIAUCSL)),
  ar1   = cumsum(abs(ar1_horizon1$forecast_errors$CPIAUCSL))
) |> 
  mutate(lasso = lasso/sum(ar1),
         ridge = ridge/sum(ar1),
         pcr = pcr/sum(ar1),
         ar1 = ar1/sum(ar1)) |> 
  pivot_longer(-date, names_to = "Model", values_to = "absolute_error") |> 
  ggplot(aes(x = date, y = absolute_error, color = Model)) +
  geom_line(size = 1) +
  labs(x = "", y = "Cumulated absolute errors", 
       title = "Cumulated absolute forecast error for inflation") +
  theme_minimal()

# Autocorrelation of the forecast errors for UNRATE
par(mfrow = c(2,2))
acf(pcr_horizon1$forecast_errors$UNRATE, main = "PCR")
acf(lasso_horizon1$forecast_errors$UNRATE, main = "LASSO")
acf(ridge_horizon1$forecast_errors$UNRATE, main = "Ridge")
acf(ar1_horizon1$forecast_errors$UNRATE, main = "AR1")
