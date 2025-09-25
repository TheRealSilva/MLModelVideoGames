# Project Title
Predicting the best platform based on its sales from different regions
https://www.kaggle.com/datasets/gregorut/videogamesales

## Problem Domain


For this problem I am doing deep investigation on, I will predict which one of these gaming platforms
based on their regional sales. I have a lot of interest in this domain since I want
to prove my point that a gaming console will indeed have a better reputation based on how much units
of games they sold in each region

## Data

The Data I am representing here is the vgsales.csv. In this data we see over 16k rows of video games
with information regards to its genre, year released, the amount of sales made in each region,
platform, rank and so on. This data set has recoreded info of all the published games from 1982 to 
present day.


## Experimental Design

To describe how will present my problem. Here is how I will construct my model:

* X represents the sales of each region that we will train 

* Y represents the all platforms existing as the targets that i chose 

## Discussion

* I might need to color code the scatter plots/legends with respects to its platforms. 
* Any video game info that has no information or N/A values of sales might have to handled
* I will label all platforms as categorical variables and encoding it
* drop any rare classes with little to no data of sales
