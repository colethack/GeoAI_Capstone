# Import
import os
import arcpy
import math
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

arcpy.env.overwriteOutput = True

# Get params
crashes = arcpy.GetParameterAsText(0)
desired_crs = arcpy.GetParameter(1)
area_boundary = arcpy.GetParameter(2) 
cell_size = arcpy.GetParameter(3)
year_field = arcpy.GetParameterAsText(4) # the field in the crashes shapefile that represents year
month_field = arcpy.GetParameterAsText(5) # the field in the crashes shapefile that represents month
roads = arcpy.GetParameter(6) # list of road layers to be clipped
intersections = arcpy.GetParameterAsText(7) # intersection shapefile for intersection density calculation
landuse = arcpy.GetParameterAsText(8) # grouped land use for land use percentage calculation
env_table = arcpy.GetParameterAsText(9) # table containing average temp, wind speed, and solar zenith angle at select locations, must be a .csv file
complete_table_out_dir = arcpy.GetParameterAsText(10) # the directory where a copy of the complete ML table can be saved to be used by pandas during model execution
train_test_split_year = arcpy.GetParameter(11) # value of the year where train and test will be split (this value is the last year of train, test is this number +1)
n_estimators = arcpy.GetParameter(12)
random_state = arcpy.GetParameter(13)
n_jobs = arcpy.GetParameter(14)
learning_rate = arcpy.GetParameter(15)
max_depth = arcpy.GetParameter(16)

# Create GDB
out_gdb = os.path.join(complete_table_out_dir, 'Crash_Prediction_Process.gdb')
if not arcpy.Exists(out_gdb):
    arcpy.management.CreateFileGDB(complete_table_out_dir, 'Crash_Prediction_Process.gdb')

# Crash point aggregation & fishnet generation
## Project crashes to desired CRS
projected_crashes = os.path.join(out_gdb, 'Projected_Crashes')
arcpy.management.Project(crashes, projected_crashes, desired_crs)

## Project area boundary to desired CRS
projected_area = os.path.join(out_gdb, 'Projected_Area')
arcpy.management.Project(area_boundary, projected_area, desired_crs)

## Generate fishnet
fishnet_grid = os.path.join(out_gdb, 'Fishnet_Grid')

extent = arcpy.Describe(projected_area).extent
xmin, ymin = extent.XMin, extent.YMin
xmax, ymax = extent.XMax, extent.YMax

ncols = math.ceil((xmax - xmin) / cell_size) # calculates how many columns and rows should be in the fishnet grid
nrows = math.ceil((ymax - ymin) / cell_size)

origin = f'{xmin} {ymin}'
y_axis = f'{xmin} {ymin + 10}' # to orient the fishnet (see documentation)

opposite_corner = (
    f'{xmin + ncols * cell_size} '
    f'{ymin + nrows * cell_size}'
)

fishnet_rectangle = os.path.join(out_gdb, 'Area_Fishnet_Rectangle')

arcpy.management.CreateFishnet(
    out_feature_class = fishnet_rectangle,
    origin_coord = origin,
    y_axis_coord = y_axis,
    cell_width = cell_size,
    cell_height = cell_size,
    number_rows = nrows,
    number_columns = ncols,
    corner_coord = opposite_corner,
    labels = 'NO_LABELS',
    geometry_type = 'POLYGON',)

fishnet_crs = arcpy.Describe(fishnet_rectangle).spatialReference
if fishnet_crs.name == 'Unknown':
    arcpy.management.DefineProjection(fishnet_rectangle, desired_crs)

arcpy.AddMessage('Fishnet grid created successfully')

## Clip fishnet to area boundaries
arcpy.analysis.Clip(fishnet_rectangle, projected_area, fishnet_grid)

## Calculate Grid_ID
arcpy.management.AddField(fishnet_grid, 'Grid_ID', 'LONG')
arcpy.management.CalculateField(fishnet_grid, 'Grid_ID', '!OBJECTID!', 'PYTHON3')

## Aggregate crash count
grid_join = os.path.join(out_gdb, 'Crash_Grid_Assignment') # maybe change out table name

arcpy.analysis.SpatialJoin(projected_crashes, fishnet_grid, grid_join,
                           join_type = 'KEEP_COMMON', match_option = 'WITHIN')

arcpy.management.AddField(grid_join, 'YearMonth', 'TEXT', field_length = 10)

arcpy.management.CalculateField(grid_join, 'YearMonth',
                                f"str(int(!{year_field}!)) + '-' + str(int(!{month_field}!)).zfill(2)", 'PYTHON3')

arcpy.AddMessage('Crash count aggregated successfully')

# Generate inital monthly table (without zero crash months)
monthly_table = os.path.join(out_gdb, 'Monthly_Crash_Counts')

arcpy.analysis.Statistics(grid_join, monthly_table,
                          statistics_fields = [['OBJECTID', 'COUNT']], case_field = ['Grid_ID', 'YearMonth'])

# Add zero crash months to table
complete_table = os.path.join(out_gdb, 'Complete_Grid_Monthly_Data')

crash_counts = {}
fields = ['Grid_ID', 'YearMonth', 'COUNT_OBJECTID']

with arcpy.da.SearchCursor(monthly_table, fields) as cursor:
    for grid_id, year_month, count in cursor:
        crash_counts[(grid_id, year_month)] = int(count or 0)

with arcpy.da.SearchCursor(projected_crashes, [year_field, month_field]) as cursor:
    year_months = [(int(row[0]), int(row[1])) for row in cursor]

start_year, start_month = min(year_months)
end_year, end_month = max(year_months)

months= []
current_year = start_year
current_month = start_month

while (current_year, current_month) <= (end_year, end_month):
    months.append(f'{current_year}-{current_month:02d}')

    current_month += 1
    if current_month > 12:
        current_month = 1
        current_year += 1

arcpy.management.CreateTable(out_gdb, 'Complete_Grid_Monthly_Data')
arcpy.management.AddField(complete_table, 'Grid_ID', 'LONG')
arcpy.management.AddField(complete_table, 'YearMonth', 'TEXT', field_length = 10)
arcpy.management.AddField(complete_table, 'CrashCount', 'LONG')

with arcpy.da.SearchCursor(fishnet_grid, ['Grid_ID']) as grid_cursor:
    grid_ids = [row[0] for row in grid_cursor]

with arcpy.da.InsertCursor(complete_table, ['GRID_ID', 'YearMonth', 'CrashCount']) as insert_cursor:
    for grid_id in grid_ids:
        for year_month in months:
            count = crash_counts.get((grid_id, year_month), 0)
            insert_cursor.insertRow([grid_id, year_month, count])

arcpy.AddMessage('Complete crash count table created successfully')

# Road density
## Project road shapefile to desired crs
merged_roads = os.path.join(out_gdb, 'Merged_Roads')
arcpy.management.Merge(inputs = roads, output = merged_roads)

roads_proj = os.path.join(out_gdb, 'Projected_Roads')
arcpy.management.Project(merged_roads, roads_proj, desired_crs)

road_grid = os.path.join(out_gdb, 'Road_Grid_Intersect')
arcpy.analysis.Intersect([fishnet_grid, roads_proj], road_grid, join_attributes = 'ALL', output_type = 'LINE')

## Calculate road lengths within grid cells
arcpy.management.AddField(road_grid, 'RoadLength_m', 'DOUBLE')
arcpy.management.CalculateGeometryAttributes(road_grid, [['RoadLength_m', 'LENGTH']], length_unit = 'METERS')

road_length_table = os.path.join(out_gdb, 'Road_Length_by_Grid')
arcpy.analysis.Statistics(road_grid, road_length_table, [['RoadLength_m', 'SUM']], 'Grid_ID')

## Calculate grid cell areas
arcpy.management.AddField(fishnet_grid, 'Area_m2', 'DOUBLE')
arcpy.management.CalculateGeometryAttributes(fishnet_grid, [['Area_m2', 'AREA']], area_unit = 'SQUARE_METERS')

## Join road lengths to complete ML table
arcpy.management.JoinField(fishnet_grid, 'Grid_ID', road_length_table, 'Grid_ID', ['SUM_RoadLength_m'])
arcpy.management.CalculateField(fishnet_grid, 'SUM_RoadLength_m',
                                '0 if !SUM_RoadLength_m! == None else !SUM_RoadLength_m!', 'PYTHON3')

## Calculate road density
arcpy.management.AddField(fishnet_grid, 'Road_Density', 'DOUBLE')
arcpy.management.CalculateField(fishnet_grid, 'Road_Density', '(!SUM_RoadLength_m! / !Area_m2!) * 1000', 'PYTHON3')

## Join field to complete ML table
arcpy.management.JoinField(complete_table, 'Grid_ID', fishnet_grid, 'Grid_ID', ['Road_Density'])

arcpy.AddMessage('Road density calculated successfully')

# Intersection density
intersections_proj = os.path.join(out_gdb, 'Intersections_Projected')
arcpy.management.Project(intersections, intersections_proj, desired_crs)

intersection_grid = os.path.join(out_gdb, 'Intersection_Grid')
arcpy.analysis.SpatialJoin(fishnet_grid, intersections_proj, intersection_grid)

arcpy.management.AddField(intersection_grid, 'Intersection_Density', 'DOUBLE')
arcpy.management.CalculateField(intersection_grid, 'Intersection_Density',
                                '(!Join_Count! / !Area_m2!) * 1000000')

arcpy.management.JoinField(fishnet_grid, 'Grid_ID', intersection_grid, 'Grid_ID',
                           fields = ['Join_Count', 'Intersection_Density'])

## Join intersection density to complete ML table
arcpy.management.JoinField(complete_table, 'Grid_ID', fishnet_grid, 'Grid_ID', ['Intersection_Density'])

arcpy.AddMessage('Intersection density calculated successfully')

# Land use - assumes land use is already appropriately grouped
landuse_proj = os.path.join(out_gdb, 'Land_Use_proj')
arcpy.management.Project(landuse, landuse_proj, desired_crs)

grid_id = 'Grid_ID'
area_field = 'Area_m2'
landuse_field = 'LU_Group'

landuse_types = ['Residential', 'Commercial_Office', 'Industrial_Transport', 'Mixed_Use',
                 'Public_Cultural_Rec', 'Parking', 'Vacant_Agriculture', 'Other_Unknown']

for landuse_type in landuse_types:
    percent_field = 'LU_' + landuse_type + '_pct'

    intersect_fc = os.path.join(out_gdb, 'temp_intersect')
    summary_table = os.path.join(out_gdb, 'temp_summary')

    arcpy.management.MakeFeatureLayer(landuse_proj, 'landuse_layer')

    where_clause = (
        f'{arcpy.AddFieldDelimiters(landuse_proj, landuse_field)} '
        f"= '{landuse_type}'")

    arcpy.management.SelectLayerByAttribute('landuse_layer', 'NEW_SELECTION', where_clause)

    arcpy.analysis.Intersect([fishnet_grid, 'landuse_layer'], intersect_fc, 'ALL', None, 'INPUT')

    arcpy.management.AddField(intersect_fc, 'Fragment_m2', 'DOUBLE')
    arcpy.management.CalculateGeometryAttributes(intersect_fc, [['Fragment_m2', 'AREA']],
                                                 area_unit = 'SQUARE_METERS')

    arcpy.analysis.Statistics(intersect_fc, summary_table, [['Fragment_m2', 'SUM']], [grid_id])

    existing_fields = [f.name for f in arcpy.ListFields(fishnet_grid)]

    if percent_field not in existing_fields:
        arcpy.management.AddField(fishnet_grid, percent_field, 'DOUBLE')

    arcpy.management.JoinField(fishnet_grid, grid_id, summary_table, grid_id, ['SUM_Fragment_m2'])

    expression = (
        '0 if !SUM_Fragment_m2! == None '
        'else (!SUM_Fragment_m2! / !Area_m2!) * 100'
    )

    arcpy.management.CalculateField(fishnet_grid, percent_field, expression, 'PYTHON3')

    arcpy.management.DeleteField(fishnet_grid, 'SUM_Fragment_m2')

    if arcpy.Exists(intersect_fc):
        arcpy.management.Delete(intersect_fc)

    if arcpy.Exists(summary_table):
        arcpy.management.Delete(summary_table)

    arcpy.management.Delete('landuse_layer')

arcpy.management.JoinField(complete_table, 'Grid_ID', fishnet_grid, 'Grid_ID',
                           ['LU_Residential_pct', 'LU_Commercial_Office_pct', 'LU_Industrial_Transport_pct',
                            'LU_Mixed_Use_pct', 'LU_Public_Cultural_Rec_pct', 'LU_Parking_pct',
                            'LU_Vacant_Agriculture_pct', 'LU_Other_Unknown_pct'])

arcpy.AddMessage('Land use percentage calculated successfully.')

# Environmental variables
env_df = pd.read_csv(env_table)
env_df['YearMonth_X_Y'] = env_df['YearMonth'].astype(str) + '_' + env_df['longitude'].astype(str) + '_' + env_df['latitude'].astype(str)

env_table_x_y = os.path.join(complete_table_out_dir, 'Environmental_Table_X_Y.csv')
env_df.to_csv(env_table_x_y, index = False)

unique_coords = os.path.join(out_gdb, 'Unique_Coords')
arcpy.conversion.ExportTable(env_table_x_y, unique_coords)
arcpy.management.DeleteIdentical(unique_coords, ['latitude', 'longitude'])

env_points = os.path.join(out_gdb, 'Environmental_Data_Points')
arcpy.management.XYTableToPoint(unique_coords, env_points, x_field = 'longitude', y_field = 'latitude')

centroids = os.path.join(out_gdb, 'Grid_Cell_Centroids')
arcpy.management.FeatureToPoint(fishnet_grid, centroids, point_location = 'CENTROID')

wgs = arcpy.Describe(env_points).spatialReference
centroids_wgs = os.path.join(out_gdb, 'Centroids_WGS')
arcpy.management.Project(centroids, centroids_wgs, wgs)

arcpy.analysis.Near(centroids_wgs, env_points, location = 'LOCATION')
arcpy.management.JoinField(complete_table, 'Grid_ID', centroids_wgs, 'Grid_ID', ['NEAR_X', 'NEAR_Y'])

arcpy.management.AddField(complete_table, 'YearMonth_X_Y', 'TEXT')
arcpy.management.CalculateField(complete_table, 'YearMonth_X_Y', "str(!YearMonth!) + '_' + str(round(!NEAR_X!, 2)) + '_' + str(round(!NEAR_Y!, 2))", 'PYTHON3')

arcpy.management.JoinField(complete_table, 'YearMonth_X_Y', env_table_x_y, 'YearMonth_X_Y', ['avg_Temp', 'avg_WindSpeed', 'avg_SolZenAng'])

arcpy.AddMessage('Enviornmental variables joined successfully')

# Export complete table to csv
arcpy.conversion.ExportTable(complete_table, os.path.join(complete_table_out_dir, 'Complete_Grid_Monthly_Data.csv'))

arcpy.AddMessage('Complete machine learning table created successfully, beginning model execution')

# MODEL(S)
## Random Forest
df = pd.read_csv(os.path.join(complete_table_out_dir, 'Complete_Grid_Monthly_Data.csv'))

df['Year'] = df['YearMonth'].str[:4].astype(int)
df['Month'] = df['YearMonth'].str[5:7].astype(int)

predictors = ['avg_Temp', 'avg_WindSpeed', 'avg_SolZenAng', 'Road_Density', 'Intersection_Density', 'LU_Residential_pct', 'LU_Industrial_Transport_pct',
              'LU_Mixed_Use_pct', 'LU_Public_Cultural_Rec_pct', 'LU_Parking_pct', 'LU_Vacant_Agriculture_pct', 'LU_Commercial_Office_pct']

target = 'CrashCount'

first_test_year = train_test_split_year + 1

train = df[df['Year'] <= train_test_split_year].copy() # ~80%
test = df[df['Year'] >= first_test_year].copy() # ~20%

X_train = train[predictors]
y_train = train[target]

X_test = test[predictors]
y_test = test[target]

rf = RandomForestRegressor(n_estimators = n_estimators, random_state = random_state, n_jobs = n_jobs)

rf.fit(X_train, y_train)

y_pred = rf.predict(X_test)
y_pred = np.maximum(y_pred, 0)

rf_mae = mean_absolute_error(y_test, y_pred)
rf_rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print('RANDOM FOREST ERROR METRICS:')
print('MAE:', rf_mae)
print('RMSE:', rf_rmse)

error_metrics = ['Mean_Absolute_Error', 'Root_Mean_Square_Error']
rf_error = [rf_mae, rf_rmse]
rf_error_df = pd.DataFrame({'Error_Metric': error_metrics, 'Random_Forest': rf_error})

rf_importance = pd.DataFrame({'Variable': predictors, 
                           'Importance': rf.feature_importances_})

rf_importance = rf_importance.sort_values('Importance', ascending = False)

print('RANDOM FOREST FEATURE IMPORTANCES:')
print(rf_importance)

test = test.copy()

test['Predicted_Crashes'] = y_pred
rf_grid_predictions = (test.groupby('Grid_ID')['Predicted_Crashes'].mean().reset_index())
rf_grid_out_table = os.path.join(complete_table_out_dir, 'RF_Predictions_Avg.csv')
rf_grid_predictions.to_csv(rf_grid_out_table, index = False)

test = df[df['Year'] >= first_test_year].copy()

X_test = test[predictors]

test['Predicted_Crashes'] = np.maximum(rf.predict(X_test), 0)

rf_monthly_predictions = test[['Grid_ID', 'Year', 'Month', 'CrashCount', 'Predicted_Crashes']].copy()
rf_monthly_out_table = os.path.join(complete_table_out_dir, 'RF_Model_Grid_Predictions.csv')
rf_monthly_predictions.to_csv(rf_monthly_out_table, index = False)

arcpy.AddMessage('Random forest model executed successfully')

# Gradient Boosting
gb_model = GradientBoostingRegressor(learning_rate = learning_rate, n_estimators = n_estimators, max_depth = max_depth, random_state = random_state)
gb_model.fit(X_train, y_train)

y_pred = gb_model.predict(X_test)
y_pred = np.maximum(y_pred, 0)

gb_mae = mean_absolute_error(y_test, y_pred)
gb_rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print('GRADIENT BOOSTING ERROR METRICS:')
print('MAE:', gb_mae)
print('RMSE:', gb_rmse)

gb_error = [gb_mae, gb_rmse]
gb_error_df = pd.DataFrame({'Error_Metric': error_metrics, 'Gradient_Boosting': gb_error})

gb_importance = pd.DataFrame({'Variable': predictors, 
                           'Importance': gb_model.feature_importances_})

gb_importance = gb_importance.sort_values('Importance', ascending = False)

print('GRADIENT BOOSTING FEATURE IMPORTANCES:')
print(gb_importance)

test = test.copy()
test['Predicted_Crashes'] = y_pred

gb_monthly_predictions = test[['Grid_ID', 'Year', 'Month', 'CrashCount', 'Predicted_Crashes']].copy()
gb_monthly_out_table = os.path.join(complete_table_out_dir, 'GB_Model_Grid_Predictions.csv')
gb_monthly_predictions.to_csv(gb_monthly_out_table, index = False)

gb_grid_predictions = (test.groupby('Grid_ID')['Predicted_Crashes'].mean().reset_index())
gb_grid_out_table = os.path.join(complete_table_out_dir, 'GB_Predictions_Avg.csv')
gb_grid_predictions.to_csv(gb_grid_out_table, index = False)

arcpy.AddMessage('Gradient boosting model executed successfully')

# XGBoost
xgb_model = XGBRegressor(n_estimators = n_estimators, learning_rate = learning_rate, max_depth = max_depth, random_state = random_state, n_jobs = n_jobs)
xgb_model.fit(X_train, y_train)

y_pred = xgb_model.predict(X_test)
y_pred = np.maximum(y_pred, 0)

xgb_mae = mean_absolute_error(y_test, y_pred)
xgb_rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print('XGBOOST ERROR METRICS:')
print('MAE:', xgb_mae)
print('RMSE:', xgb_rmse)

xgb_error = [xgb_mae, xgb_rmse]
xgb_error_df = pd.DataFrame({'Error_Metric': error_metrics, 'XGBoost': xgb_error})

xgb_importance = pd.DataFrame({'Variable': predictors, 
                           'Importance': xgb_model.feature_importances_})
xgb_importance = xgb_importance.sort_values('Importance', ascending = False)

print('XGBOOST FEATURE IMPORTANCES:')
print(xgb_importance)

test = test.copy()
test['Predicted_Crashes'] = y_pred

xgb_monthly_predictions = test[['Grid_ID', 'Year', 'Month', 'CrashCount', 'Predicted_Crashes']].copy()
xgb_monthly_out_table = os.path.join(complete_table_out_dir, 'XGB_Model_Grid_Predictions.csv')
xgb_monthly_predictions.to_csv(xgb_monthly_out_table, index = False)

xgb_grid_predictions = (test.groupby('Grid_ID')['Predicted_Crashes'].mean().reset_index())
xgb_grid_out_table = os.path.join(complete_table_out_dir, 'XGB_Predictions_Avg.csv')
xgb_grid_predictions.to_csv(xgb_grid_out_table, index = False)

arcpy.AddMessage('XGBoost model executed successfully')

# Create error metrics table
combined_error = rf_error_df.merge(gb_error_df, on = 'Error_Metric', how = 'outer')
combined_error = combined_error.merge(xgb_error_df, on = 'Error_Metric', how = 'outer')
combined_error.to_csv(os.path.join(complete_table_out_dir, 'Combined_Error_Metrics.csv'), index = False)

arcpy.AddMessage('Error metrics table saved to output directory successfully')

# Create importance table
rf_importance = rf_importance.rename(columns = {'Importance': 'RF_Importance'})
gb_importance = gb_importance.rename(columns = {'Importance': 'GB_Importance'})
xgb_importance = xgb_importance.rename(columns = {'Importance': 'XGB_Importance'})

combined_importances = rf_importance.merge(gb_importance, on = 'Variable', how = 'outer')
combined_importances = combined_importances.merge(xgb_importance, on = 'Variable', how = 'outer')
combined_importances.to_csv(os.path.join(complete_table_out_dir, 'Combined_Feature_Importances.csv'), index = False)

arcpy.AddMessage('Feature importances table saved to output directory successfully')

# Combine results into one .csv
rf_mp_df = pd.read_csv(rf_monthly_out_table)
rf_mp_df = rf_mp_df.rename(columns = {'Predicted_Crashes': 'RF_Predicted_Crashes'})
gb_mp_df = pd.read_csv(gb_monthly_out_table)
gb_mp_df = gb_mp_df.rename(columns = {'Predicted_Crashes': 'GB_Predicted_Crashes'})
xgb_mp_df = pd.read_csv(xgb_monthly_out_table)
xgb_mp_df = xgb_mp_df.rename(columns = {'Predicted_Crashes': 'XGB_Predicted_Crashes'})

merge_fields = ['Grid_ID', 'Year', 'Month', 'CrashCount']
combined_monthly_predictions = rf_mp_df.merge(gb_mp_df, on = merge_fields, how = 'outer')
combined_monthly_predictions = combined_monthly_predictions.merge(xgb_mp_df, on = merge_fields, how = 'outer')

combined_monthly_predictions = combined_monthly_predictions.sort_values('Grid_ID')
combined_monthly_predictions.to_csv(os.path.join(complete_table_out_dir, 'Combined_Models_Predictions.csv'), index = False)

arcpy.AddMessage('Complete combined predictions table saved to output directory successfully')

rf_gp_df = pd.read_csv(rf_grid_out_table)
rf_gp_df = rf_gp_df.rename(columns = {'Predicted_Crashes': 'RF_Avg_Predicted_Crashes'})
gb_gp_df = pd.read_csv(gb_grid_out_table)
gb_gp_df = gb_gp_df.rename(columns = {'Predicted_Crashes': 'GB_Avg_Predicted_Crashes'})
xgb_gp_df = pd.read_csv(xgb_grid_out_table)
xgb_gp_df = xgb_gp_df.rename(columns = {'Predicted_Crashes': 'XGB_Avg_Predicted_Crashes'})

combined_grid_predictions = rf_gp_df.merge(gb_gp_df, on = 'Grid_ID', how = 'outer')
combined_grid_predictions = combined_grid_predictions.merge(xgb_gp_df, on = 'Grid_ID', how = 'outer')

combined_grid_predictions = combined_grid_predictions.sort_values('Grid_ID')
combined_grid_predictions.to_csv(os.path.join(complete_table_out_dir, 'Combined_Avg_Predictions.csv'), index = False)

arcpy.AddMessage('Complete average crash count table saved to output directory successfully')

# Join combined results into original table
comparison_table = os.path.join(out_gdb, 'Test_Year_Avgs')
arcpy.conversion.ExportFeatures(fishnet_grid, comparison_table)
arcpy.management.JoinField(comparison_table, 'Grid_ID', os.path.join(complete_table_out_dir, 'Combined_Avg_Predictions.csv'), 'Grid_ID',
                           ['RF_Avg_Predicted_Crashes', 'GB_Avg_Predicted_Crashes', 'XGB_Avg_Predicted_Crashes'])

crash_df = pd.read_csv(os.path.join(complete_table_out_dir, 'Complete_Grid_Monthly_Data.csv'))
crash_df['Year'] = crash_df['YearMonth'].str[:4].astype(int)
crash_df_copy = crash_df[crash_df['Year'] >= first_test_year].copy()
crash_df_agg = crash_df_copy.groupby('Grid_ID', as_index = False).agg(actual_avg_crashes = ('CrashCount', 'mean'))
crash_df_out_path = os.path.join(complete_table_out_dir, 'Avg_Crashes_per_Cell_by_Test_Month.csv')
crash_df_agg.to_csv(crash_df_out_path, index = False)

arcpy.management.JoinField(comparison_table, 'Grid_ID', crash_df_out_path, 'Grid_ID', ['actual_avg_crashes'])

# Calculate Variance
arcpy.management.AddField(comparison_table, 'RF_Variance', 'DOUBLE')
arcpy.management.CalculateField(comparison_table, 'RF_Variance', '!RF_Avg_Predicted_Crashes! - !actual_avg_crashes!', 'PYTHON3')

arcpy.management.AddField(comparison_table, 'GB_Variance', 'DOUBLE')
arcpy.management.CalculateField(comparison_table, 'GB_Variance', '!GB_Avg_Predicted_Crashes! - !actual_avg_crashes!', 'PYTHON3')

arcpy.management.AddField(comparison_table, 'XGB_Variance', 'DOUBLE')
arcpy.management.CalculateField(comparison_table, 'XGB_Variance', '!XGB_Avg_Predicted_Crashes! - !actual_avg_crashes!', 'PYTHON3')

arcpy.management.DeleteField(comparison_table, ['SUM_RoadLength_m', 'Join_Count'])
arcpy.management.AlterField(comparison_table, 'actual_avg_crashes', new_field_alias = 'Actual_Avg_Crashes')

# Delete everything from the output gdb execept for the Test_Year_Avgs feature layer
items_to_delete_out_gdb = [fishnet_rectangle, centroids_wgs, grid_join, env_points, fishnet_grid, centroids, intersection_grid, intersections_proj,
             landuse_proj, merged_roads, monthly_table, projected_area, projected_crashes, roads_proj, road_grid, road_length_table,
             unique_coords]

arcpy.management.ClearWorkspaceCache(out_gdb)
for item in items_to_delete_out_gdb:
    arcpy.management.Delete(item)

# Copy the four main output tables into the gdb
arcpy.conversion.ExportTable(os.path.join(complete_table_out_dir, 'Combined_Models_Predictions.csv'),
                             os.path.join(out_gdb, 'Combined_Model_Predictions'))
arcpy.conversion.ExportTable(os.path.join(complete_table_out_dir, 'Combined_Error_Metrics.csv'),
                             os.path.join(out_gdb, 'Combined_Error_Metrics'))
arcpy.conversion.ExportTable(os.path.join(complete_table_out_dir, 'Combined_Feature_Importances.csv'),
                             os.path.join(out_gdb, 'Combined_Feature_Importances'))

# Delete all files except for the gdb
items_to_delete_out_dir = [crash_df_out_path, env_table_x_y, rf_monthly_out_table, rf_grid_out_table, gb_monthly_out_table, gb_grid_out_table,
                           xgb_monthly_out_table, xgb_grid_out_table, os.path.join(complete_table_out_dir, 'Combined_Avg_Predictions.csv'),
                           os.path.join(complete_table_out_dir, 'Combined_Error_Metrics.csv'),
                           os.path.join(complete_table_out_dir, 'Combined_Feature_Importances.csv'),
                           os.path.join(complete_table_out_dir, 'Combined_Models_Predictions.csv'),
                           os.path.join(complete_table_out_dir, 'Complete_Grid_Monthly_Data.csv')]

for item in items_to_delete_out_dir:
    os.remove(item)

arcpy.AddMessage('Variance of average crash count joined to comparison table successfully')
arcpy.AddMessage('Tool execution complete')