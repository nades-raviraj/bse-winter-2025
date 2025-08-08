## Macro-Forecasting: Machine Learning vs. Time series methods
## Practice Session 3
## Andrea Rolando (UPF and BSE)

setwd("~/Desktop/winter school Christian/codes_2025")

## Load libraries
library(tidyverse)
library(lubridate)
library(gridExtra)
library(kableExtra)
library(rpart)
library(rpart.plot)
library(randomForest)
library(xgboost)


## load useful functions
preprocessing_scripts_env <- new.env()    
file.sources = list.files(paste0(getwd(), c("/sourcecode/")), 
                          pattern=".R$", full.names=TRUE, ignore.case=TRUE,
                          recursive = TRUE)
sapply(file.sources, source, preprocessing_scripts_env)
attach(preprocessing_scripts_env, name="sourced_scripts")

## policy-relevant variables
target_variables <- c("UNRATE", "W875RX1", "GS10", 
                      "CPIAUCSL", "WPSFD49207", "PAYEMS", 
                      "HOUST", "INDPRO", "M2SL", "SP500")


fredmd <- read_csv("data/current.csv") |> 
  rename_with(~gsub(":", "", .x, fixed = TRUE), .cols = starts_with("S&P")) |> 
  rename_with(~gsub(" ", "", .x, fixed = TRUE), .cols = starts_with("S&P")) |> 
  rename_with(~gsub("&", "", .x, fixed = TRUE), .cols = starts_with("S&P")) 

d <- preprocess_fredmd(fredmd, startdate = "1959-01-01")

# add 12 months of lags
d_lag <- add_lags(d, maxlag = 12)

# add squared terms
x_lag2 <- d_lag[,-1]^2 |> 
  rename_with(~ paste0(.x, "_squared", recycle0 = TRUE))
d_lag2 <- cbind(d_lag, x_lag2)


## OLS regression: too many variables
d_lag2 <- d_lag2 |> 
  mutate(dummy_covid = (sasdate>=ymd("2020-01-01") & sasdate<=ymd("2020-09-09"))*1)

d_regression <- d_lag2 |> 
  select(UNRATE, contains("_lag"), dummy_covid) |> 
  scale() |> 
  as_tibble() 

dim(d_regression)

# ======================== REGRESSION TREES ====================================
idx_train <- 1:400
idx_test  <- (400+1):nrow(d_regression)

# fit a regression tree model
fit_cart <- rpart(UNRATE ~ .,
                  method = "anova", # for continuous target variables
                  data = d_regression)

rpart.plot(fit_cart)

# pruning the tree
fit_cart <- rpart(UNRATE ~ ., 
                  method = "anova", 
                  data = d_regression,
                  control = list(minsplit = 20, # min number of observations needed to split a node
                                 maxdepth = 8,  # maximum depth of the tree
                                 cp = 0.015))   # complexity parameter

rpart.plot(fit_cart)

# refit the model on the first 400 observations of the data and plot in-sample and out of sample predicted values
fit_cart <- rpart(UNRATE ~ ., 
                  method = "anova", 
                  data = d_regression[idx_train,],
                  control = list(minsplit = 20,
                                 maxdepth = 8,
                                 cp = 0.015))
# get predictions
forecast_cart <- predict(fit_cart, newdata = d_regression[idx_test,])
# plot actual vs predicted values
plot_ts(select(d_regression,UNRATE), date = d$sasdate[13:nrow(d)]) +
  geom_line(aes(y=c(predict(fit_cart, newdata = d_regression[idx_train,]), idx_test*NA)), 
            col = "darkgrey") +
  geom_line(aes(y=c(idx_train*NA, forecast_cart)), col = "red")

# ========================= RANDOM FORESTS =====================================
rf_fit <- randomForest(UNRATE ~ . , 
                       data = d_regression,
                       nodesize = 20,
                       importance = TRUE,
                       do.trace = TRUE,
                       ntree=300)

varImpPlot(rf_fit, main="Variable Importance Plot")

# get predictions
forecast_rf <- predict(rf_fit, newdata = d_regression[idx_test,])

# plot results
plot_ts(select(d_regression,UNRATE), date = d$sasdate[13:nrow(d)]) +
  geom_line(aes(y=c(predict(rf_fit, newdata = d_regression[idx_train,]), idx_test*NA)), col = "darkgrey") +
  geom_line(aes(y=c(idx_train*NA, forecast_rf)), col = "red")

# ============================== XGBOOST =======================================
data_xgb <- xgb.DMatrix(data = as.matrix(select(d_regression, -UNRATE)),
                        label = d_regression$UNRATE)
params <- list(objective = "reg:squarederror", eta = 0.1, max_depth = 6)

xgb_fit <- xgboost(data = data_xgb[idx_train,],
                   nround = 100,
                   params = params)

# get predictions
forecast_xgb <- predict(xgb_fit, newdata = data_xgb[idx_test,])

plot_ts(select(d_regression,UNRATE), date = d$sasdate[13:nrow(d)]) +
  geom_line(aes(y=c(predict(xgb_fit, newdata = data_xgb[idx_train,]), idx_test*NA)), 
            col = "darkgrey") +
  geom_line(aes(y=c(idx_train*NA, predict(xgb_fit, newdata = data_xgb[idx_test,]))), 
            col = "red")

# ================================= KNN ========================================
knn_fit <- caret::knnreg(UNRATE ~ ., data = d_regression[idx_train,], k = 4)
knn_pred <- predict(knn_fit, newdata = d_regression)
forecast_knn <- knn_pred[idx_test]

plot_ts(select(d_regression,UNRATE), date = d$sasdate[13:nrow(d)]) +
  geom_line(aes(y=c(knn_pred[idx_train], idx_test*NA)), color = "darkgrey") +
  geom_line(aes(y=c(idx_train*NA, knn_pred[idx_test])), color = "red")

# possible solution for poor performance of knn?
x_pc_train <- prcomp(d_regression[idx_train, -1], rank. = 8)$x
x_pc_test  <- prcomp(d_regression[idx_test, -1],  rank. = 8)$x
d_pc       <- as_tibble(cbind(UNRATE = d_regression$UNRATE, 
                              rbind(x_pc_train, x_pc_test)))

knn_fit <- caret::knnreg(UNRATE ~ ., data = d_pc[idx_train,], k = 4)
forecast_knn_pc <- predict(knn_fit, newdata = d_pc)

plot_ts(select(d_regression,UNRATE), date = d$sasdate[13:nrow(d)]) +
  geom_line(aes(y=c(forecast_knn_pc[idx_train], idx_test*NA)), color = "darkgrey") +
  geom_line(aes(y=c(idx_train*NA, forecast_knn_pc[idx_test])), color = "red")

