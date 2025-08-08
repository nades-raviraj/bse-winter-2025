## Macro-Forecasting: Machine Learning vs. Time series methods
## Practice Session 1
## Andrea Rolando (UPF and BSE)

setwd("~/Desktop/winter school Christian/codes_2025")

# Load libraries
library(tidyverse)
library(lubridate)
library(gridExtra)

# --------------------------------- Load useful functions --------------------------------------------------------
preprocessing_scripts_env <- new.env()    
file.sources = list.files(paste0(getwd(), c("/sourcecode/data_preprocessing/")), 
                          pattern=".R$", full.names=TRUE, ignore.case=TRUE)
sapply(file.sources, source, preprocessing_scripts_env)
attach(preprocessing_scripts_env, name="sourced_scripts")

# FRED MD dataset: https://research.stlouisfed.org/econ/mccracken/fred-databases/
# Preprocessing routine: follow McCracken and Ng (2016) https://www.jstor.org/stable/44166591
# Here, focus on 10 most relevant variables considered in Kim and Swanson (2010): https://www.sciencedirect.com/science/article/pii/S0304407613001978?via%3Dihub

# Policy-relevant variables (as in Kim and Swanson)
target_variables <- c("UNRATE", "W875RX1", "GS10", 
                      "CPIAUCSL", "WPSFD49207", "PAYEMS", 
                      "HOUST", "INDPRO", "M2SL", "S&P 500")
# Load data
fredmd <- read_csv("data/current.csv")
# get transformation codes
tcodes <- unlist(fredmd[1, -1])
d      <- fredmd[-1,]
d[,1]  <- as.Date(unlist(d[,1]), "%m/%d/%Y")

# example tcodes
tcodes[target_variables]

# ---------------------------------- Preprocessing routine:--------------------------------------------------------
## 1. ------------ STATIONARITY ------------------------------------------------
d_stationary <- transform_fred(d, tcode = tcodes, verbose = FALSE)

# missing values are introduced due to transformation
cat("\n", sum(is.na(d_stationary)) - sum(is.na(d)), "missing values have been introduced")

## 2. ------------ OUTLIERS ----------------------------------------------------
count_outlier(d_stationary, n_iqr = 10)
d_outlier <- outlier_to_missing(d_stationary)

sum(is.na(d_outlier))

## 3. ----------- MISSING VALUES -----------------------------------------------
# Follow procedure outlined in McCracken and Ng (2016), based on the Stock and Watson EM algorithm (2002)

# Sketch of the algorithm: 
# EM:
# a. scale data
# b. initialize the missing values to zero (columm mean)
# c. extract the first r principal components (choose the optimal r with IC)
# d. compute a "reconstruction" of the dataset based on PCs
# e. impute the missing values reconstucted
# f. repeat until convergence of the PCs
# g. back-scale 

# Repeat EM for many different values of r 
# for each r estimate the reconstructed dataset 
# compute for each r (X - Xhat_r)^2 + penalize based on r
# r* is the one which minimizes the IC


# Finally, impute dataset using r* PC (following EM steps)
r_star <- optimal_r(d_outlier[,-1], r_max = 10, ic = "ICp2")$r_star
d_imputed <- em_impute(d_outlier, r = r_star)

sum(is.na(d_imputed))

## ----------------- TO SUM UP: ------------------------------------------------
# Wrapper function
preprocess_fredmd <- function(fredmd, r = 8, thresh = 0.01, verbose = TRUE){
  ## extract data and transformation codes
  d <- as_tibble(fredmd[-1,])
  tcodes <- unlist(fredmd[1,-1])
  
  ## execute the preprocessing pipeline
  d_stationary <- transform_fred(d, tcode = tcodes)
  d_outlier <- outlier_to_missing(d_stationary)
  d_imputed <- em_impute(d_outlier, r, thresh, verbose)
  
  ## Subset after 1960
  d_imputed$sasdate <- as.Date(d_imputed$sasdate, "%m/%d/%Y")
  d_imputed <- filter(d_imputed, sasdate >= ymd("1960-01-01"))
  
  ## output
  return(d_imputed)
}

preprocessed_data <- preprocess_fredmd(fredmd)
compare_data(filter(d, sasdate >= ymd("1960-01-01")), preprocessed_data,
             ribbon_labs = c("Raw data", "Preprocessed data"))

plot_ts(preprocessed_data[, target_variables], date = preprocessed_data$sasdate)

# ------------------------------- REAL TIME (vs PSEUDO REAL TIME) FORECASTING ----------------------------------------
# Load vintages
vintage_files <- paste0("data/vintages/", list.files("data/vintages"))
vintage_list   <- lapply(vintage_files, data.table::fread, na.strings = c("NA", ""))
vintage_list <- lapply(vintage_list, drop_na, sasdate)
# adjust broken date in vintage 292
vintage_list[[292]]$sasdate <- c(vintage_list[[291]]$sasdate, "10/1/2023")

# Obtain forecasts from the vintages, fitting an AR(1): 
h <- 1
y_pred <- y_true <- test_date <- rep(NA, length(vintage_files)-h)
for (v in 1:(length(vintage_files)-h)) {
  fredmd_vintage <- vintage_list[[v]] 
  d_vintage      <- preprocess_fredmd(fredmd_vintage)
  fredmd_next    <- vintage_list[[v+h]][nrow(fredmd_vintage)+1,] 
  test_date[v]   <- as.character(as.Date(fredmd_next$sasdate, "%m/%d/%Y"))
  
  cat("\n\nVintage", v, " of ", length(vintage_files)-1,
      "\nlast training date:", as.character(last(d_vintage$sasdate)),
      "\nlast testing date: ", test_date[v])
  
  # predict next change unrate(t+1) - unrate(t)
  y <- d_vintage$UNRATE
  delta_pred <- predict(arima(y, order = c(1,0,0)), n.ahead = h)$pred[h]
  
  ## predict next unrate
  y_pred[v]  <- last(fredmd_vintage$UNRATE) + delta_pred
  y_true[v]  <- fredmd_next$UNRATE[nrow(fredmd_next)]
}

# pseudo real-time
h <- 1
idx_test <- which(d$sasdate == ymd(test_date[1]))
t_max     <- nrow(d)
y_pred_pseudo <- y_true_pseudo <- rep(NA, length(test_date))
for (i in 1:(length(test_date))) {
  train_i <- fredmd[1:(idx_test+i-1),] # idx_test included because first row is transformation
  test_i  <- fredmd[idx_test+i+h-1,]
  train_prep <- preprocess_fredmd(train_i)
  
  cat("\n\nTest", i, " of ", length(test_date),
      "\nTesting date: ", test_date[i])
  
  # predict next change unrate(t+1) - unrate(t)
  y <- train_prep$UNRATE
  delta_pred <- predict(arima(y, order = c(1,0,0)), n.ahead = h)$pred[h]
  
  ## predict next unrate
  y_pred_pseudo[i]  <- last(train_i$UNRATE) + delta_pred
  y_true_pseudo[i]  <- test_i$UNRATE[nrow(test_i)]
}

# Plot results
grid.arrange(
  plot_ts(data.frame(UNRATE = y_true), date = ymd(test_date)) +
    geom_line(aes(y = y_pred), col = "darkred"),
  plot_ts(data.frame(UNRATE = y_true_pseudo), date = ymd(test_date)) +
    geom_line(aes(y = y_pred_pseudo), col = "darkgreen")
)

# ------------------------ Obtain MSE ------------------------------------------
rbind(real_time = sqrt(mean((y_pred-y_true)^2)),
      pseudo    = sqrt(mean((y_pred_pseudo-y_true_pseudo)^2))) |> round(3)

# Draw cumulative MSE over time
# compute the forecast errors
err_model <- y_true-y_pred
# compute the (normalized) cumulated absolute errors and convert to ts object
err2_model <- ts(cumsum(abs(err_model)), start = c(2000, 1), frequency = 12)
# plot the cumulated absolute errors over time
plot.ts(err2_model/sum(abs(err_model)), lwd = 2,
        ylab = "Cumulated absolute errors",
        main = "Forecast errors over time",
        xlab = "")
rect(2020.25,-1,2020.8,1.5,col = rgb(0.6,0.1,0.1,1/4))
