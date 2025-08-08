get_covid_data <- function(model, date=c('2020-01-01', "2020-09-01")) {
  ## setup covid dates
  covid_date=as.Date(date)
  idx <-model$forecast_errors$sasdate<covid_date[1] | model$forecast_errors$sasdate>covid_date[2]

  ## select results in non-covid period
  model$forecast_errors      <- model$forecast_errors[idx,]
  model$forecasts            <- model$forecasts[idx,]
  model$ground_truth$sasdate <- as.Date(model$ground_truth$sasdate, format = "%m/%d/%Y")
  model$ground_truth         <- model$ground_truth[idx,]
  
  return(model)
}