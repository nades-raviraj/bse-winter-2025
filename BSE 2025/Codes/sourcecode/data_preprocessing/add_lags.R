add_lags <- function(d, maxlag = 12) {
  varnames <- names(d[,-1])
  nvar     <- length(varnames)
  lag_list   <- lapply(1:maxlag, function(p) lagmatrix(x = d[,-1], p=p))
  lag_matrix <- do.call(cbind, lag_list)
  colnames(lag_matrix) <- paste0(rep(varnames, times = maxlag), 
                                 "_lag", 
                                 rep(1:maxlag, each = nvar))
  d_withlag  <- cbind(d, lag_matrix)
  d_withlag[(maxlag+1):nrow(d_withlag), ]
}