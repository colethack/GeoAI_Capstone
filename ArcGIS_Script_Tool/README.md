# Purpose
This ArcGIS Pro script tool compares the crash prediction accuracy of three machine learning regression models: Random Forest, Gradient Boosting, and XGBoost. The tool first takes a raw set of crash location points and aggregates them within a fishnet grid. It then calculates/joins environmental and spatial variables to the complete aggregated table. It will then run this table through each machine learning model and generate appropriate outputs for model comparison. For the purposes of this script tool, each model will use a roughly identical set of parameters.

## Required Python Modules
* Included with ArcGIS Pro:
    * arcpy
    * math
    * numpy
    * os
    * pandas
* Require user to install within ArcGIS Pro:
    * scikit-learn
    * xgboost

# Data Inputs
## Overview
This script tool expects 17 parameters when opened in ArcGIS Pro. They are as follows:

## Parameters
1. **Raw Crash Data Layer (*Feature Layer, Points*):** A layer made up of points representing crash locations across multiple years within the desired area's boundaries.
2. **Desired Spatial Reference (*Spatial Reference*):** The spatial reference that all feature layers will be projected to while the script tool runs.
3. **Area Boundary (*Feature Layer, Polygon*):** A layer featuring one polygon representing the area (municipality, etc.) that the fishnet grid will be created within.
4. **Desired Cell Size (*Long*):** The length, in meters, of one side of each square grid cell that will be created by the fishnet grid. Default is 250. Note that this fishnet grid will be clipped to the area boundary, resulting in some non-square grid cells.
5. **Year Field (*Field*):** The field within the raw crash data layer that contains the year each crash observation occured in.
6. **Month Field (*Field*):** The field within the raw crash data layer that contains the month each crash observation occured in.
7. **Road Feature Layers (*One or more Feature Layers, Polyines*):** One or more non-network layers that represent roads within the area boundary (e.g. one highways layer, one major roads layer, and one minor roads layer).
8. **Intersection Feature Layer (*Feature Layer, Points*):** A layer containing points that represent intersection locations within the area boundary.
9. **Land Use Feature Layer (*Feature Layer, Polygons*):** A layer containing parcel-like polygons representing the areas within the area boundary that fall under eight distinct land use types.  Data must be reclassified into these eight land use types prior to tool execution: 'Residential', 'Commercial_Office', 'Industrial_Transport', 'Mixed_Use', 'Public_Cultural_Rec', 'Parking', 'Vacant_Agriculture', and 'Other_Unknown'.
10. **Environmental Variables Table (*Table*):** A table containing the average temperature, wind speed, and solar zenith angle at different coordinate locations across (and ideally slightly beyond) the area boundary. These coordinate locations should be roughly equidistant and must be stored in two separate fields as 'latitude' and 'longitude'. Additionally, average temperature, wind speed, and solar zenith angle must be stored in separate fields called 'avg_Temp', 'avg_WindSpeed', and 'avg_SolZenAng', respectively.
11. **Geodatabase Output Directory (*Folder*):** The directory in which a geodatabase containing output tables and a feature layer can be saved during and after the tool's execution. Temporary files will also be created in this folder outside of the geodatabase and deleted at the end of the tool's execution.
12. **Train/Test Split Year (*Long*):** The value of the last year of desired training data for the ML models. The following year will be the beginning of test data. It is recommended to use 80% of your data for training and the remaining 20% for testing. 
13. **'n-estimators' value (*Long*):** Sets the number of individual decision trees in the Random Forest model and the number of sequential decision trees in the Gradient Boosting and XGBoost models. Default is 500.
14. **'random_state' value (*Long*):** Sets a seed for each model's random number generator. Default is 42.
15. **'n_jobs' value (*Long*):** Controls the number of CPU cores the Random Forest and XGBoost models will run on. A value of 1 will disallow your CPU from running in parallel. A positive value greater than 1 will use that number of CPU cores. Default is -1, using all available CPU cores.
16. **'learning_rate' value (*Double*):** Controls the rate at which the Gradient Boosting and XGBoost models will update after each step of prediction. For the purpose of this tool, both models use the same learning rate. Default is 0.05.
17. **'max_depth' value (*Long*):** Sets the maximum number of times each tree can split from its root in the Gradient Boosting and XGBoost models. Default is 3.

# Outputs
## Overview
This script tool generates five outputs within the output geodatabase: one feature layer and four standalone tables. Other temporary outputs are generated within the folder containing the output geodatabase during tool execution. These temporary outputs are deleted at the end of the script. If they appear to remain in this folder within the ArcGIS Pro catalog pane, refresh that folder within the pane.

## Final Outputs
* **Crash Count Prediction Comparison Layer (*'Test_Year_Avgs' in the output .gdb*):** Contains average actual and predicted crash counts for each grid cell across the entirety of the test data period, as well as variance from actual crash count for each model and all variables used during machine learning. The fields contain the following values:
    - Grid_ID: A unique ID assigned to each grid cell during fishnet grid creation.
    - Area_m2: The area of each grid cell in square meters. This is important as not all grid cells are perfect squares.
    - Road_Density: The road length, measured in kilometers, per square kilometer of area in each grid cell.
    - Intersection_Density: The number of intersections per square kilometer of area in each grid cell.
    - LU_{Land Use Class}_pct: Eight fields follow this format, with each representing the percent coverage of that land use class in each grid cell.
    - Actual_Avg_Crashes: The actual number of average aggregated crashes across the test data period in each grid cell.
    - RF_Avg_Predicted_Crashes: The number of average crashes predicted by Random Forest across the test data period in each cell.
    - GB_Avg_Predicted_Crashes: The number of average crashes predicted by Gradient Boosting across the test data period in each cell.
    - XGB_Avg_Predicted_Crashes: The number of average crashes predicted by XGBoost across the test data period in each cell.
    - RF_Variance: The difference between the average crashes predicted by Random Forest and the actual average crashes that occured during the test data period.
    - GB_Variance: The difference between the average crashes predicted by Gradient Boosting and the actual average crashes that occured during the test data period.
    - XGB_Variance: The difference between the average crashes predicted by XGBoost and the actual average crashes that occured during the test data period.
* **Combined Complete Model Predictions (*Combined_Models_Predictions*):** Contains the predicted crash counts by each model for each grid cell per test data year and month. Also contains the actual aggregated crash counts for these periods.
* **Complete Machine Learning Table (*Complete_Grid_Monthly_Table*):** A copy of the table used by the machine learning models. Many of the fields within this table will match those within the crash count prediction comparison layer.
* **Combined Model Error Metrics (*Combined_Error_Metrics*):** Contains the mean abosulte error (MAE) and root mean square error (RMSE) from each model's execution.
* **Combined Model Feature Importances (*Combined_Feature_Importances*):** Contains the feature imporatnces of each variable used during each model's execution.