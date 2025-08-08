#' Tune and estimate penalized time-series regression
#'
#' @param d_train A dataset containing the target variable in a named column "y"
#' @param regularization Type of penalization in regression estimation. One of
#' "none","lasso", "adaptive_lasso".
#'
#' @return A model object that can be passed through the predict function
#' @export
#'
#' @examples
#' 
tune_predict_penalized <- function(d_train, 
                                   d_test,
                                   regularization = c("none",
                                                      "lasso", 
                                                      "adaptive_lasso", 
                                                      "ridge", 
                                                      "elastic_net")) {
    
  ## Use rolling window cross validation (caret)
  window_control <- caret::trainControl(method = "timeslice",
                                                initialWindow = floor(nrow(d_train)*0.9),
                                                horizon = 3,
                                                fixedWindow = FALSE,
                                                allowParallel = FALSE)
  
  ## Run tuning and estimation of the best model
  if (regularization == "none") {
    ## Simple pcr
    model <- lm(y ~ ., data = d_train)
    pred <- predict(model, newdata = d_test)
  }
  if (regularization == "lasso") {
    ## Rolling-window cross validation
    model <- caret::train(y ~ . ,
                          data = d_train,
                          method = "glmnet",
                          family = "gaussian",
                          trControl = window_control,
                          tuneGrid = data.frame(alpha = 1,
                                                lambda = c(0,
                                                           0.001, 0.003, 0.005, 0.007, 
                                                           0.01, 0.03, 0.05, 0.07,  
                                                           0.1, 0.3, 0.5, 0.7)),
                          metric='RMSE')

    
    pred <- predict(object = model$finalModel,
                    newx = as.matrix(d_test),
                    s = model$bestTune$lambda)
    
  } else if (regularization == "adaptive_lasso") {
    ## Step 1 - Ridge regression to initialize the variable-specific penalty factors
    model_ridge <- caret::train(y ~ . ,
                          data = d_train,
                          method = "glmnet",
                          family = "gaussian",
                          trControl = window_control,
                          tuneGrid = data.frame(alpha = 0,    # Ridge
                                                lambda = c(0,
                                                           0.001, 0.003, 0.005, 0.007, 
                                                           0.01, 0.03, 0.05, 0.07,  
                                                           0.1, 0.3, 0.5, 0.7)),
                          metric='RMSE')
    
    ## Define penalty factors as 1/|ridge_estimates|
    ridge_estimates <- coef(model_ridge$finalModel, s = model_ridge$bestTune$lambda)[-1]
    tau <- 1
    penalty.factor <- 1/abs(ridge_estimates)^tau
    penalty.factor[penalty.factor == Inf] <- 999999999 
    
    ## Step 2 - LASSO with variable-specific penalty factors
    model <- caret::train(y ~ . ,
                          data = d_train,
                          method = "glmnet",
                          penalty.factor = penalty.factor,
                          family = "gaussian",
                          trControl = window_control,
                          tuneGrid = data.frame(alpha = 1,    # Lasso
                                                lambda = c(0,
                                                           0.001, 0.003, 0.005, 0.007, 
                                                           0.01, 0.03, 0.05, 0.07,  
                                                           0.1, 0.3, 0.5, 0.7)),
                          metric='RMSE')
    
    ## Get predictions
    pred <- predict(object = model$finalModel,
                    newx = as.matrix(d_test),
                    s = model$bestTune$lambda)
    
  } else if (regularization == "ridge") {
    ## Fit ridge regression
    model <- caret::train(y ~ . ,
                          data = d_train,
                          method = "glmnet",
                          family = "gaussian",
                          trControl = window_control,
                          tuneGrid = data.frame(alpha = 0,    # Ridge
                                                lambda = c(0,
                                                           0.001, 0.003, 0.005, 0.007, 
                                                           0.01, 0.03, 0.05, 0.07,  
                                                           0.1, 0.3, 0.5, 0.7)),
                          metric='RMSE')
    
    
    ## Get predictions
    pred <- predict(object = model$finalModel,
                    newx = as.matrix(d_test),
                    s = model$bestTune$lambda)
    
    
  } else if (regularization == "elastic_net") {
    ## Fit ridge regression
    model <- caret::train(y ~ . ,
                          data = d_train,
                          method = "glmnet",
                          family = "gaussian",
                          trControl = window_control,
                          tuneGrid = expand.grid(alpha  = c(0.2, 0.4, 0.5, 0.6, 0.8),    
                                                lambda = c(0,
                                                           0.001, 0.003, 0.005, 0.007, 
                                                           0.01, 0.03, 0.05, 0.07,  
                                                           0.1, 0.3, 0.5, 0.7)),
                          metric='RMSE')
    
    
    ## Get predictions
    pred <- predict(object = model$finalModel,
                    newx = as.matrix(d_test),
                    s = model$bestTune$lambda)
    
    
  }
  
  ## Output prediction
  pred
}





