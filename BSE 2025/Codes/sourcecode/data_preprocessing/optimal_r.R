optimal_r <- function(d, r_max, ic = c('ICp1','ICp2', 'ICp3')){
  
  ic <- match.arg(ic, several.ok = FALSE)
  # if(!(ic %in% paste0("ICp", 1:3))){
  #   stop("ic must be either 'ICp1','ICp2'or 'ICp3'")
  # }
  IC_r <- rep(0,r_max)
  
  ## scale data
  Z <- cbind(d[,1], scale(d[,-1]))
  n <- ncol(Z)-1
  t <- nrow(Z)
  
  ## Penalty
  if(ic == "ICp1"){
    g <- ((n+t)/(n*t))*log(n*t/(n+t))
  } else if(ic == "ICp2"){
    g <- ((n+t)/(n*t))*log(min(n,t))
  } else if(ic == "ICp3"){
    g <- log(min(n,t))/min(n,t)
  }
  
  ## compute reconstruction error for each r
  for (r in 1:r_max) {
    message("r = ", r, " of ", r_max, "\r", appendLF = F)
    # impute
    result         <- em_impute(Z, r, verbose = FALSE)
    # get reconstructed values
    pca            <- stats::prcomp(result[,-1], rank. = r)
    reconstruction <- pca$x %*% t(pca$rotation)
    # compute IC
    Vr <- sum((result[,-1]-reconstruction)^2)/(n*t)
    IC_r[r] <- log(Vr)+r*g
  }
  
  list(r_star = which.min(IC_r), values = IC_r)
}
