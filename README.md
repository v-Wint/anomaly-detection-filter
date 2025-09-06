# Time Series Processing Pipeline

This workflow includes **data acquisition, trend extraction, data modelling, anomaly detection, extrapolation, and filtering**.

## Features

1. **Data acquisition**  
   Load weekly Dow Jones quotes using HTML parsing.

2. **Trend extraction**  
   Extract underlying trend using least-squares polynomial regression. The polynomial degree is chosen by optimizing the MAE score.

3. **Data modelling**  
   Simulate realistic data by adding periodic noise and anomalies to the trend.

4. **Anomaly detection**  
   Remove anomalies using an **online sliding window** approach. Values deviating more than `q*σ` from the current window’s std are replaced by the window mean. The first window uses a **Median Absolute Deviation (MAD)** derived std for robust detection.

5. **Extrapolation**  
   Predict future values using the optimized polynomial regression model.

6. **Filtering**  
   Smooth the signal using **time-varying alpha-beta** and **alpha-beta-gamma filters**.

7. **Visualization**  
   Plot and output statistical characteristics of the original and modelled data, including regression coefficients.
