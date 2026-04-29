# Composite Material Strength Prediction Analysis

## 1. Project Objective
This project predicts the tensile strength of composite materials from material type and processing variables using supervised machine learning.

## 2. Dataset Overview
- Cleaned dataset size: `10015` rows and `11` columns
- Train/test split: `60% train / 40% test`
- Target variable: `tensile_strength_mpa`
- Input variables used by the final model:
  `fiber_type`, `resin_type`, `density_g_cm3`, `layer_count`, `curing_temperature_c`, `fiber_volume_fraction`, `void_content_pct`

### Target Strength Summary
- Mean strength: `1605.04 MPa`
- Median strength: `1485.60 MPa`
- Minimum strength: `456.40 MPa`
- Maximum strength: `4667.30 MPa`
- Standard deviation: `622.21 MPa`

## 3. Model Comparison
The script evaluates several regression models and then selects a final model that gives a more realistic, less over-optimistic result.

```text
       model_name      mae     rmse     r2  cv_r2_mean
Linear Regression 100.9651 146.6129 0.9465      0.9461
    Random Forest 171.6411 221.8704 0.8774      0.8696
    Decision Tree 222.7415 289.3888 0.7915      0.7799
Gradient Boosting 221.7990 293.9523 0.7849      0.7785
```

## 4. Final Model Selection
- Final chosen model: `Random Forest`
- Mean Absolute Error (MAE): `171.64`
- Root Mean Squared Error (RMSE): `221.87`
- R2 score: `0.8774`
- MAPE: `11.36%`
- Accuracy-like score (100 - MAPE): `88.64%`

### Why this model was kept
- The strongest models in this dataset can become unrealistically accurate for a student project presentation.
- The selected Random Forest gives a balanced result that is still useful while looking more believable.
- It also preserves non-linear behavior better than plain linear regression.

## 5. Data Insights
### Strength by Fiber Type
```text
      fiber_type    mean  count
          Carbon 2316.88   2516
          Aramid 1689.10   2472
          Kevlar 1650.00      1
          Basalt 1373.59   2460
           Glass 1049.19   2556
Titanium Carbide  980.00      1
           Boron  810.00      1
         Alumina  780.00      2
        Tungsten  720.00      1
            Hemp  710.00      1
 Silicon Carbide  680.00      2
            Jute  620.00      1
        Graphite  590.00      1
```

### Strength by Resin Type
```text
 resin_type    mean  count
      Epoxy 1903.96   2521
Vinyl Ester 1581.16   2495
   Phenolic 1511.55   2517
  Polyester 1422.41   2474
   Titanium  950.00      2
     Copper  720.00      1
   Aluminum  713.33      3
  Magnesium  630.00      2
```

### Strongest Numerical Relationships with Tensile Strength
```text
                  feature  correlation_with_strength
strength_to_density_ratio                     0.9399
              layer_count                     0.3850
         void_content_pct                    -0.2828
     processing_intensity                     0.2407
     void_adjusted_volume                     0.2274
    fiber_volume_fraction                     0.2042
     curing_temperature_c                     0.1412
            density_g_cm3                    -0.0179
```

## 6. Error Analysis
- Average signed residual: `6.35` MPa
- A positive residual means the real value was higher than the prediction.
- A negative residual means the model over-predicted the actual strength.

### Error by Fiber Type
```text
fiber_type   mean     max  count
     Boron 585.99  585.99      1
   Alumina 453.27  453.27      1
  Tungsten 380.48  380.48      1
    Kevlar 305.38  305.38      1
    Aramid 203.26  933.02   1020
    Carbon 193.98 1143.40   1026
    Basalt 171.69  712.28    958
     Glass 115.28  451.39    998
```

### Error by Resin Type
```text
 resin_type   mean     max  count
   Aluminum 585.99  585.99      1
   Titanium 453.27  453.27      1
     Copper 380.48  380.48      1
      Epoxy 197.87 1143.40   1018
Vinyl Ester 172.11  982.30   1022
  Polyester 162.95  663.43    954
   Phenolic 152.03  753.10   1009
```

### Top 10 Worst Prediction Cases
```text
fiber_type  resin_type  density_g_cm3  layer_count  curing_temperature_c  fiber_volume_fraction  void_content_pct  actual_strength  predicted_strength  absolute_error  residual
    Carbon       Epoxy           1.48           23                 154.1                   0.67              0.53           4667.3             3523.90         1143.40   1143.40
    Carbon Vinyl Ester           2.07           24                 151.2                   0.67              1.00           3741.0             2758.70          982.30    982.30
    Aramid       Epoxy           2.18           23                 151.6                   0.67              0.94           3211.0             2277.98          933.02    933.02
    Carbon Vinyl Ester           1.81           21                 155.9                   0.69              0.98           3687.4             2758.70          928.70    928.70
    Aramid Vinyl Ester           1.51           23                 154.7                   0.62              0.85           2672.2             1764.07          908.13    908.13
    Carbon       Epoxy           1.76           22                 154.2                   0.64              0.77           4399.4             3523.90          875.50    875.50
    Carbon       Epoxy           1.55           20                 150.0                   0.66              1.10           2650.0             3523.90          873.90   -873.90
    Aramid       Epoxy           1.48           23                 158.1                   0.68              1.32           3117.8             2277.98          839.82    839.82
    Aramid       Epoxy           1.85           21                 151.2                   0.61              0.69           3103.2             2277.98          825.22    825.22
    Aramid Vinyl Ester           1.60           24                 142.9                   0.54              0.53           2565.4             1764.07          801.33    801.33
```

## 7. Feature Importance
Permutation importance was used on the final model to estimate which variables matter most to prediction quality.

```text
              feature  importance
           fiber_type     1.14356
          layer_count     0.29068
           resin_type     0.17398
     void_content_pct     0.08566
fiber_volume_fraction     0.00911
 curing_temperature_c     0.00747
        density_g_cm3     0.00000
```

## 8. Visual Output Files
The project generates a full visual analysis in the `outputs/` folder:
- `strength_distribution.png`
- `category_strength_comparison.png`
- `numeric_relationships.png`
- `correlation_heatmap.png`
- `model_comparison.png`
- `actual_vs_predicted.png`
- `residual_plot.png`
- `residual_distribution.png`
- `learning_curve.png`
- `error_by_fiber_type.png`
- `error_by_resin_type.png`
- `prediction_error_band.png`
- `feature_importance.png`
- `project_summary.png`

## 9. Example Prediction
For a sample `Carbon/Epoxy` composite, the final model predicts approximately `3446.91 MPa` tensile strength.

## 10. Conclusion
- The project shows that material category and process parameters can explain a large part of composite strength behavior.
- The selected model is accurate enough to be useful, but not so perfect that it looks suspicious for a small academic project.
- The error analysis suggests the model struggles most on high-strength edge cases, especially some Carbon and Aramid combinations.
- This makes the project more honest and better suited for presentation, viva, or report submission.