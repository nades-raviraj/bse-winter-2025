## Set of functions to estimate and predict the ARMA(1,1)-TGARCH(1,1) model

## filter 
arma11tgarch11_filter <- function(y, params){
  # initializations
  c      <- params[1]
  phi    <- params[2]
  theta  <- params[3]
  omega  <- params[4]
  alpha  <- params[5]
  beta   <- params[6]
  gamma  <- params[7]
  t_max  <- length(y)
  
  eps  <- c(0, rep(NA, t_max-1))
  sig2 <- c(1, rep(NA, t_max-1))
  z    <- rep(NA, t_max)
  loglik <- 0
  sig2[1] <- var(y)
  z[1]    <- y[1]/sqrt(sig2[1])
  # for loop calculating one-step-ahead
  for (t in 2:t_max){
    eps[t]  <- y[t] - c - phi*y[t-1] - theta*eps[t-1]
    sig2[t] <- omega + alpha*y[t-1]^2 + beta*sig2[t-1] + gamma*y[t-1]^2*(y[t-1]<0)
    z[t]    <- eps[t]/sqrt(sig2[t])
  }
  # loglik
  loglik <-  - sum(log(sig2[2:t_max])) - sum(eps[2:t_max]^2/sig2[2:t_max])  # *0.5 + constant terms 
  
  # output
  return(list(sig2   = sig2, 
              eps    = eps,
              z      = z, 
              loglik = loglik))
}


## likelihood
arma11tgarch11_objective <- function(y, params) {
  #initializations
  c      <- params[1]
  phi    <- params[2]
  theta  <- params[3]
  omega  <- params[4]
  alpha  <- params[5]
  beta   <- params[6]
  gamma  <- params[7]
  t_max  <- length(y)
  res_filter <- arma11tgarch11_filter(y, params)
  sig2 <- res_filter$sig2
  eps <- res_filter$eps
  
  # if-else statement calculating negative loglik
  if (all(is.finite(params)) & (alpha+beta+gamma/2)<1) {
    neg_loglik <- -res_filter$loglik
  } else {
    neg_loglik <- Inf
  }
  return(neg_loglik)
}


## MLE
arma11tgarch11_mle <- function(y, params) {
  # nlminb function optimizing parameters 
  fit <- nlminb(start = params, objective = arma11tgarch11_objective, 
                y = y, 
                lower = c(-1, -0.999, -0.999, -1, 0.01, 0.01, 0.001), 
                upper = c( 1,  0.999,  0.999,  1, 0.9, 0.9, 0.9))
  
  ## output
  names(fit$par) <- c("c", "phi", "theta", "omega", "alpha", "beta", "gamma")
  fit$par
}




## predict 
arma11tgarch11_predict <- function(mle_params, newy, probs = c(0.05, 0.95), gaussian = FALSE) {
  newy <- as.vector(newy)
  filter_values <- arma11tgarch11_filter(newy, mle_params)
  eps    <- filter_values$eps
  sig2   <- filter_values$sig2
  z      <- filter_values$z
  const  <- mle_params[1]
  phi    <- mle_params[2]
  theta  <- mle_params[3]
  
  predicted_value <- const + phi*newy + theta*eps
  
  if (gaussian) {
    quantiles_z <- qnorm(probs)
  } else {
    quantiles_z <- quantile(z, probs)
  }

  ## output
  cbind(predicted_value, 
        predicted_value + sqrt(sig2)%*%t(quantiles_z))
}


