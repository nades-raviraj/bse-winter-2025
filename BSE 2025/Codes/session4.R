## Macro-Forecasting: Machine Learning vs. Time series methods
## Practice Session 4
## Andrea Rolando (UPF and BSE)

setwd("~/Desktop/winter school Christian/codes_2025")

# Load libraries
library(tidyverse)
library(lubridate)
library(gridExtra)
library(nnet)
library(torch)

# load useful functions
preprocessing_scripts_env <- new.env()    
file.sources = list.files(paste0(getwd(), c("/sourcecode/")), 
                          pattern=".R$", full.names=TRUE, ignore.case=TRUE,
                          recursive = TRUE)
sapply(file.sources, source, preprocessing_scripts_env)
attach(preprocessing_scripts_env, name="sourced_scripts")

d <- read_csv("data/d_regression.csv")
d_regression <- d[,-1]
idx_train <- 1:400
idx_valid <- 401:500
idx_test  <- 501:nrow(d_regression)

# -------------- Object-Oriented Programming: the R6 class ---------------------
# Load the R6 library for OOP in R
library(R6)

# Class definition
Calculator <- R6Class(
  # classname
  "Calculator",
  
  # public access slots of the class
  public = list(
    sum = 0,
    add = function(x = 1) {
      self$sum <- self$sum + x 
      invisible(self)
    },
    product = function(x, y) {
      x*y
    }
  )
)

# Class instantiation: it instantiates (creates) an object of the Calculator class
calculator1 <- Calculator$new()
class(calculator1)

calculator1$add(5)
calculator1$sum

# multiply and return the result (without affecting the object)
calculator1$product(5, -1)

# introspection: lists all public members
names(calculator1)

# class inheritance: CalculatorChatty has all the attributes and methods of Calculator
CalculatorChatty <- R6Class(
  "CalculatorChatty", 
  # inherit from Calculator
  inherit = Calculator,
  public = list(
    add = function(x = 1) {
      cat("Adding ", x, "\n", sep = "")
      super$add(x = x)
    }
  )
)

# Instantiating CalculatorChatty
calculator2 <- CalculatorChatty$new()
calculator2$add(10)$add(1)$sum

# How to define a dataset in R6 class
DatasetExample <- R6Class(
  "DatasetExample", 
  
  public = list(
    x = NA, # stores the dataset 
    n_lags = NA, # number of previous values to use as input
    starts = NA, # indices for starting points of training sequences
    
    ## Initialize self: constructing the dataset: we need as input only the data itself and the number of previous values to use as input
    initialize = function(x, n_lags) {
      
      # store the data
      self$x <- x
      
      # length of each training sequence
      self$n_lags <- n_lags
      
      # number of training sequences
      self$starts <- 1:(length(self$x) - self$n_lags)
      
      invisible(self)
    },
    
    ## Define the getitem() function, that returns a pair (x, y) --> Retrieving data
    getitem = function(i) {
      # select training sequence
      start <- self$starts[i] # input sequence
      end <- start + self$n_lags - 1 # target value
      
      # return a pair (x,y)
      list(
        x = self$x[start:end],
        y = self$x[end + 1]
      )
    }
  ))

datasetexample1 <- DatasetExample$new(x = d_regression$UNRATE, n_lags = 12)
datasetexample1$getitem(1)

# ======================== NEURAL NETWORKS: MLP ================================
# ------------------------ Possibility 1: nnet package -------------------------
library(nnet)
d_net <- d_regression |>
  select(UNRATE, ends_with("_lag1"))

net_fit <- nnet(UNRATE ~ ., data = d_net[idx_train,], 
                size = c(4), # number of neurons to use
                linout = TRUE)

net_pred <- predict(net_fit, newdata = d_net)

plot_ts(select(d_regression,UNRATE), date = d$sasdate) +
  geom_line(aes(y=c(net_pred[idx_train], idx_valid*NA, idx_test*NA)), color = "darkgrey") +
  geom_line(aes(y=c(idx_train*NA, idx_valid*NA, net_pred[idx_test])), color = "red")

# --------------------- Possibility 2: torch library ---------------------------
## Roadmap: 
# 1. dataloader definition (training, validation and testing)
# 2. model architecture
# 3. training the model
# 4. making predictions
# 5. visualizing results

## Convert our input data to tensors (fundamental data structure for neural networks)
## Train
x_train <- d_net[idx_train, -1] |> 
  as.matrix() |> 
  torch_tensor(dtype = torch_float(), requires_grad = TRUE) # requires_grad means that gradients will be computed (for back propagation)

y_train <- d_net$UNRATE[idx_train] |> 
  as.numeric() |> 
  torch_tensor(dtype = torch_float(), requires_grad = TRUE)

## Validation
x_valid <- d_net[idx_valid, -1] |> 
  as.matrix() |> 
  torch_tensor(dtype = torch_float())

y_valid <- d_net$UNRATE[idx_valid] |> 
  as.numeric() |> 
  torch_tensor(dtype = torch_float())

## Testing
x_test <- d_net[idx_test, -1] |> 
  as.matrix() |> 
  torch_tensor(dtype = torch_float())

y_test <- d_net$UNRATE[idx_test] |> 
  as.numeric() |> 
  torch_tensor(dtype = torch_float())

## define network architecture
net = nn_module(
  "class_net",
  
  initialize = function(){  
    self$linear1 = nn_linear(127,6) # first layer: 127 inputs -> 6 neurons
    self$linear2 = nn_linear(6,2) # second layer: 6 neurons -> 2 neurons
    self$linear3 = nn_linear(2,1) # third layer: 2 neurons -> 1 output
  },
  
  forward = function(x){ # defining the forward pass
    x |> 
      self$linear1() |>  
      nnf_softshrink(lambd = 0.05) |> # activation function: softshrink
      # nnf_tanhshrink() |>
      # nnf_sigmoid() |> 
      # nnf_relu() |> 
      self$linear2() |> 
      nnf_hardshrink(lambd = 0.01) |> # activation function: hardshrink
      self$linear3() |>  
      nnf_softshrink(lambd = 0.05) # final activation function
  }
)

## Instantiate the model class
model <- net()

## check dimensions - predictions with random pre-initialized weights
pred_temp <- model(x_train)
pred_temp <- torch::torch_reshape(pred_temp, shape = nrow(pred_temp))
head(pred_temp)

## Define loss function and algorithm for numerical optimization
# loss function
criterion <- nn_mse_loss()  
# optimizer
optimizer <- optim_adam(model$parameters, lr = 0.001)

# --------------------------- Model training -----------------------------------
model$train()
epochs <- 10000

# Train the net
for(i in 1:epochs){
  
  # reset gradients
  optimizer$zero_grad()
  
  # get predictions out of current parameters
  y_pred <- model(x_train) |> 
    torch_reshape(-1)
  
  # compute loss mean((predictions-truth)^2)
  loss <- criterion(y_pred, y_train)
  
  # compute gradients using back-propagation (chain rule)
  loss$backward()
  
  # ADAM step (refined stochastic gradient descent)
  optimizer$step()
  
  
  # Check Training
  if(i %% 100 == 0){
    cat("\nEpoch:", i,"Training loss: ", loss$item())
    
    y_pred_valid <- model(x_valid) |> 
      torch_reshape(-1)
    loss_valid <- criterion(y_pred_valid, y_valid)
    cat("\nEpoch:", i,"Validation loss: ", loss_valid$item())
    
  }
}

model$eval() # "prediction mode" ()
pred_nn <- rbind(as.matrix(model(x_train$detach())), 
                 as.matrix(model(x_valid$detach())), 
                 as.matrix(model(x_test)$detach()))[,1]

forecast_mlp <- pred_nn[idx_test]

plot_ts(select(d_regression,UNRATE), date = d$sasdate) +
  geom_line(aes(y=c(pred_nn[idx_train], idx_valid*NA, idx_test*NA)), color = "darkgrey", alpha = 0.7) +
  geom_line(aes(y=c(idx_train*NA, pred_nn[idx_valid], idx_test*NA)), color = "steelblue", alpha = 0.7) +
  geom_line(aes(y=c(idx_train*NA, idx_valid*NA, pred_nn[idx_test])), color = "red", alpha = 0.7)

# ======================== RECURRENT NEURAL NETWORKS ===========================
## Roadmap:
# 1. dataset creation
# 2. dataloader definition (training, validation and testing)
# 3. model architecture
# 4. training the model
# 5. making predictions
# 6. visualizing results

## Define the dataset class
ts_dataset <- dataset(
  name = "ts_dataset",
  # the dataset in recurrent networks is organized in a list of
  # - y: the value of the target that we want to predict
  # - x: a vector containing the sequence of n_lags observations before y
  
  # initialize parameters of the model 
  initialize = function(x, n_lags) {
    
    # length of each training sequence
    self$n_lags <- n_lags
    
    # number of training sequences
    self$x <- torch_tensor(x) 
    self$starts <- 1:(length(self$x) - self$n_lags)
  },
  
  # define the getitem() function, that returns a pair (x, y)
  .getitem = function(i) {
    # select training sequence
    start <- self$starts[i]
    end <- start + self$n_lags - 1
    
    # return a pair (x,y)
    list(
      x = self$x[start:end] |> torch_reshape(c(-1, 1)),
      y = self$x[end + 1] |> torch_reshape(1)
    )
  },
  
  # define length() function, that returns the number of training pairs (x,y)
  .length = function() {
    length(self$starts) 
  }
)

## Define the dataloader for mini-batches (for reducing the computational time)
# training set
d_train <- ts_dataset(d_regression$UNRATE[idx_train], n_lags = 12)
train_dl <- d_train |> dataloader(batch_size = 32, shuffle = TRUE)

# validation set
d_valid <- ts_dataset(d_regression$UNRATE[idx_valid], n_lags = 12)
valid_dl <- d_valid %>% dataloader(batch_size = 32)

# testing set
d_test <- ts_dataset(d_regression$UNRATE[idx_test], n_lags = 12)
test_dl <- d_test %>% dataloader(batch_size = 1)

## Define the architecture of the model 
model <- nn_module(
  
  # initialize structure of the network
  initialize = function(type, input_size, hidden_size, num_layers = 1, dropout = 0) {
    self$type <- type # can be either gru or lstm, choosing the recurring layer type
    self$num_layers <- num_layers
    self$type <- if (type == "gru") nn_gru else if (type == "lstm") nn_lstm
    
    # define type of hidden layer
    self$rnn <- self$type(
      input_size = input_size, # number of input features (1 if univariate ts)
      hidden_size = hidden_size, # number of neurons in hidden layers
      num_layers = num_layers, # number of stacked RNN layers
      dropout = dropout, # dropout rate for regularization (to avoid overfitting)
      batch_first = TRUE # batch size comes first in input shape
    )
    
    # linear output
    self$output <- nn_linear(hidden_size, 1) # this maps the hidden state -> output 
  },
  
  # forward pass: this passes through the RNN
  forward = function(x) {
    # list of [output, hidden]
    x <- self$rnn(x)[[1]]
    # output size: (batch_size, n_timesteps, hidden_size)
    
    # from the output, we only want the final timestep
    x <- x[ , dim(x)[2], ]
    # size is: (batch_size, hidden_size)
    
    # feed this to a single output neuron
    x %>% self$output() 
    # final size is (batch_size, 1)
  }
)

## Instantiate RNN
device <- "cpu"
net <- model(type = "gru", input_size = 1, hidden_size = 8, num_layers = 4)
net <- net$to(device = device)
net$train() # set the model to training mode

## Choose optimizer and number of epochs
optimizer <- optim_adam(net$parameters, lr = 0.001)
num_epochs <- 100

## Train the model
net$train()
for (epoch in 1:num_epochs) {
  coro::loop(for (b in train_dl) {
    # set gradients to zero
    optimizer$zero_grad()
    
    # compute loss
    output <- net(b$x$to(device = device))
    target <- b$y$to(device = device)
    loss <- nnf_mse_loss(output, target)
    
    # backward-propagate gradients
    loss$backward()
    # update
    optimizer$step()
  })
  
  # print train and validation loss
  if (epoch%%5 == 0) {
    cat("\nEpoch", epoch, "| Training: loss:", loss$item())
    coro::loop(for (b in valid_dl) {
      output <- net(b$x$to(device = device))
      target <- b$y$to(device = device)
      loss_valid <- nnf_mse_loss(output, target)
    })
    cat("\n         | Validation loss:", loss_valid$item())
  }
}

## Get in-sample and out-sample predictions
net$eval()
full_dataloader <- d_regression$UNRATE |> 
  ts_dataset(n_lags = 12) |> 
  dataloader(batch_size = nrow(d_regression), shuffle = FALSE)

preds <- rep(NA, 12)
coro::loop(for (b in full_dataloader) {
  out <- net(b$x$to(device = device))
  preds <- c(preds, as.numeric(out))
})

preds <- readRDS("savedobjects/session03-preds_gru.RDS")

forecast_rnn <- preds[idx_test]

plot_ts(select(d_regression,UNRATE), date = d$sasdate) +
  geom_line(aes(y=c(preds[idx_train], idx_valid*NA, idx_test*NA)), color = "darkgrey", alpha = 0.7) +
  geom_line(aes(y=c(idx_train*NA, preds[idx_valid], idx_test*NA)), color = "steelblue", alpha = 0.7, size = 1.5) +
  geom_line(aes(y=c(idx_train*NA, idx_valid*NA, preds[idx_test])), color = "red", alpha = 0.7, size = 1.5)

# ======================== RESULTS COMPARISON ==================================
# we will compare RMSE of: regression trees, random forests, xgboost, knn, mlp and rnn
# compare results
forecasts <- list(
  forecast_cart = readRDS("savedobjects/session03-forecast_cart.RDS")[101:368],
  forecast_rf   = readRDS("savedobjects/session03-forecast_rf.RDS")[101:368],
  forecast_xgb  = readRDS("savedobjects/session03-forecast_xgb.RDS")[101:368],
  forecast_knn  = readRDS("savedobjects/session03-forecast_knn.RDS")[101:368],
  forecast_mlp  = forecast_mlp,
  forecast_rnn  = forecast_rnn
)

rmse <- lapply(forecasts, function(x) sqrt(mean((x-d_regression$UNRATE[idx_test])^2, na.rm = T)))
do.call(rbind, rmse) |>  round(2)



