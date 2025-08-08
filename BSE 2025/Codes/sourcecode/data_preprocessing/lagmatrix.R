lagmatrix <- function(x, p = 1) {
  x <- as.matrix(x)
  stopifnot(nrow(x) > p)
  ## lag a matrix
  zeros <- matrix(rep(NA, ncol(x)*p), nrow = p)
  rbind(zeros, x[1:(nrow(x)-p), , drop = FALSE])
  # apply(x, 2, function(z) c(rep(0, p), z[1:(length(z)-p)]))
}
