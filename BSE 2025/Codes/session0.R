## Macro-Forecasting: Machine Learning vs. Time series methods
## Practice Session 0
## Andrea Rolando (UPF and BSE)


# Quick intro to R and tidyverse ------------------------------------------

## for loop
a <- 1
for (i in 1:10) {
  cat("\nIteration", i)
  a <- a + 1
}
a

## while loop 
a <- 1
while (a < 11) {
  a <- a + 1
}
a

## if-else
a <- 0
b <- 0
if (a+b==2) {
  print("condition 1")
} else if (a+b==1) {
  print("condition 2")
} else {
  print("no condition is met")
}


## functions
x <- matrix(rnorm(100, mean = 10, sd = 2), 10, 10)

myscale <- function(x) {
  x_scaled <- scale(x)
  means <- colMeans(x_scaled)
  sds   <- apply(x_scaled, 2, sd)
  
  ## output
  list(
    means = means,
    sds   = sds
  )
}

myscale(x)

## vectorised functions much faster loops
## apply(): works on rows or columns of a matrix or a data frames
## lapply(): works on lists and data frames


# install.packages("tidyverse")
# install.packages("lubridate")

library(tidyverse) # dplyr, ggplot2,...
library(lubridate)

# tibbles
tab <- tibble(
  date = ymd(paste0("200", 0:9, "-01-01")),
  group = rep(c("A", "B"), each = 5),
  value = rnorm(10)
)

tab |> 
  mutate(dummy = (date >= ymd("2003-01-01"))*1) |> 
  filter(dummy > 0) |> 
  group_by(group) |> 
  summarise(value = mean(value))

# |> is the base R pipe operator: passes the output of one function directly into the next function
# %>% is the tidyverse pipe operator

tab |> 
  ggplot(aes(x = date, y = value, color = group)) +
  geom_line()

# ggplot:
# aes defines the aesthetics: what variables map to which visual properties
# geom_* are functions: it adds graphical elements (points, lines, bars, ...)






