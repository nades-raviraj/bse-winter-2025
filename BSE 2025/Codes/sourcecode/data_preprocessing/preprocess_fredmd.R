preprocess_fredmd <- function(fredmd, r = 8, thresh = 0.01, verbose = TRUE,
                              startdate = "1960-01-01"){
  
  ## extract data and transformation codes
  d <- as_tibble(fredmd[-1,])
  tcodes <- unlist(fredmd[1,-1])
  
  ## execute the preprocessing pipeline
  d_stationary <- transform_fred(d, tcode = tcodes, verbose = verbose)
  d_outlier <- outlier_to_missing(d_stationary)
  d_imputed <- em_impute(d_outlier, r, thresh, verbose = verbose)
  
  ## Subset after 1960
  d_imputed$sasdate <- as.Date(d_imputed$sasdate, "%m/%d/%Y")
  d_imputed <- filter(d_imputed, sasdate >= ymd(startdate))
  
  ## output
  return(d_imputed)
}
