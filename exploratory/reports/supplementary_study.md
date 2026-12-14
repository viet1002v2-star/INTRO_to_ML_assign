# Supplementary study: outliers, feature redundancy and model interpretation

This study started with two unusual values in `material_flexibility` in the Urban Infrastructure Failure Risk dataset. I wanted to understand whether cleaning them actually improved the models, and later why the models could maintain similar predictive performance while using the features differently.

The real-data supplementary experiments use the 364 observations in the training partition. I use the term *suspected errors* because the original measurements are not available for verification. The designated test partition is not used in these supplementary comparisons. The initial coursework EDA did access the full dataset; I discuss this limitation at the end.

## 1. Initial observations and experimental design

At first, I noticed two outliers in `material_flexibility`. Both had a value of 91.16, while the other values were between 24.9 and 40.5. Normally, I would use an IQR fence to identify outliers, treat them as missing values and fill them using median imputation before training the models. However, I wondered whether cleaning these two values would actually improve model performance.

I already knew from the coursework analysis that some features were strongly correlated and that removing certain features did not necessarily reduce AUC. I also expected linear models to be sensitive to extreme input values, although I did not know how much difference two unusual observations would make in a dataset of this size.

So I first designed an experiment with four conditions:

| Condition | Treatment |
|---|---|
| RAW | Keep the original values. |
| CLEAN | Flag values outside the 3×IQR fence, then use median imputation. |
| DROP | Remove the entire `material_flexibility` feature. |
| CLIP | Cap the extreme values at the IQR fence. |

I tried five model configurations because they learn in different ways. Logistic Regression learns coefficients, Decision Trees learn splitting rules, Neural Networks learn nonlinear relationships, and Gradient Boosting combines multiple trees. If similar results appeared across these models, I would have more reason to investigate the dataset itself rather than just one algorithm.

| Model | Fixed hyperparameters |
|---|---|
| LR-L1 | C = 1 |
| LR-L2 | C = 1 |
| Decision Tree | Maximum depth 5, minimum leaf size 10 |
| Neural Network | 2 tanh hidden units, alpha = 1 |
| Gradient Boosting | Learning rate 0.3, maximum depth 3, 300 trees |

I used the hyperparameters selected in the main coursework. I kept them fixed so that changing the treatment would not also change the search procedure. Each condition used the same stratified 5-fold cross-validation repeated 10 times (seed 42), giving 50 paired fold scores. The IQR fences, imputers and scalers were fitted within each training fold. The L1 SAGA solver was not explicitly seeded, so its numerical results can vary slightly between runs.

I compared ROC AUC using the Nadeau–Bengio corrected paired t-test, with the validation-to-training size ratio approximated by 73/291. I also used Holm correction across the 30 pairwise comparisons (six condition pairs for each of five models). This accounts for multiple testing; the corrected t-test approximately accounts for dependence between CV folds.

## 2. Do different outlier treatments change AUC?

The results were quite surprising to me. Cleaning or not cleaning the outliers barely changed the mean AUC, and removing the entire feature did not produce a statistically detectable decrease either.

| Model | RAW | CLEAN | DROP | CLIP |
|---|---:|---:|---:|---:|
| LR-L1 | .9644 | .9642 | .9647 | .9646 |
| LR-L2 | .9604 | .9633 | .9640 | .9634 |
| Decision Tree | .9451 | .9451 | .9441 | .9451 |
| Neural Network | .9661 | .9666 | .9672 | .9659 |
| Gradient Boosting | .9689 | .9700 | .9687 | .9689 |

| Statistical comparison | Result |
|---|---:|
| Significant comparisons using naive paired t-tests (p < .05) | 7/30 |
| Significant using corrected paired t-tests (p < .05) | 0/30 |
| Significant after Holm correction | 0/30 |
| LR-L2 RAW − CLEAN mean AUC difference | −.0029 |
| 95% corrected CI for LR-L2 RAW − CLEAN | [−.0155, +.0096] |
| Largest absolute mean AUC difference (LR-L2 RAW vs DROP) | .0037 |

![Paired differences in AUC](../../results/figs_outlier/fig1_auc_paired_differences.png)

The sample is small, and only two rows are affected (about 0.55% of the training data). This limits my ability to detect small effects. However, low statistical power does not itself explain why the observed differences are small. I suspected that other features might already contain much of the information provided by `material_flexibility`.

For the Decision Tree and Gradient Boosting, RAW and CLIP also gave identical fold AUCs. An extreme value can be capped without changing its tree partition if it remains beyond the relevant split thresholds.

## 3. Looking at individual folds

Next, I wanted to know why LR-L2 lost some AUC when I kept the outliers. Instead of only looking at the mean of the 50 folds, I checked whether the two outliers were in the training or validation set.

| Outliers in validation | Number of folds | Mean LR-L2 AUC difference (RAW − CLEAN) |
|---|---:|---:|
| 0 | 34 | +.0006 |
| 1 | 12 | +.0003 |
| 2 | 4 | −.0427 |

I found that most of the observed loss came from just four folds. When both outliers were in validation, the RAW model had been trained on rows without these extreme values. Its material flexibility coefficient was between +0.43 and +0.56 per standard deviation. It then predicted failure probabilities between .995 and 1.000 for the two blocks, even though both were non-failures.

When at least one outlier was present during training, the model learned a much smaller coefficient for this feature (absolute value no greater than .093 per standard deviation in these folds). This suggested that the model could adapt to the unusual values it encountered during training but could not automatically adapt to a new corrupted input during inference.

![Fold-level extrapolation behaviour](../../results/figs_outlier/fig2_mechanism_inference_extrapolation.png)

This was the first reason I started to distinguish training-time corruption from inference-time corruption. I also wanted to know whether the smaller coefficient meant the model was using another feature instead.

## 4. Looking beyond AUC: coefficients and interpretation

If the AUC barely changed, were the models before and after cleaning really learning the same thing? I compared the coefficients of the Logistic Regression models.

| LR-L2 material flexibility coefficient | RAW | CLIP | CLEAN |
|---|---:|---:|---:|
| Fit on the full training partition (per SD) | −.026 | +.199 | +.434 |
| Coefficient per original unit | −.005 | +.070 | +.160 |
| Bootstrap sign consistency | .52 | .88 | .94 |
| Sign disagrees with CLEAN on the same bootstrap sample | 47% | 6% | — |

The standard deviation itself changes with cleaning, so I included the coefficient per original unit as well. The sign change is still present. The coefficient of `surface_debris` increased from approximately .93 under CLEAN to 1.27 under RAW, while `asset_density` barely changed (.955 to .953).

If I only looked at AUC, I might have concluded that cleaning was not particularly important. However, if I wanted to use the model to understand which features were associated with infrastructure failure, cleaning made a considerable difference.

I did not want to draw a conclusion from two fits alone. I used 1,000 bootstrap resamples of the training partition, with the same resamples shared between conditions, to examine coefficient stability. Under RAW, surface debris had the largest numeric coefficient in 65.5% of resamples, compared with 37.6% under CLEAN. Material flexibility had the largest numeric coefficient in 13.3% of CLEAN resamples.

I also looked at LR-L1 because L1 regularisation can reduce coefficients to zero. In the full training-partition fits, material flexibility was not selected under any of the four conditions. In the bootstrap fits, however, the selection frequency changed.

| LR-L1 bootstrap result | CLEAN | RAW |
|---|---:|---:|
| Material flexibility selected | 54% | 22% |
| Feature selection Jaccard similarity | .62–.67 across all conditions | .62–.67 across all conditions |

The Jaccard similarity is the size of the intersection of two selected feature sets divided by the size of their union. Its relatively low value suggests that selection is unstable even without the two unusual values. A feature being selected by L1 does not necessarily mean that it is more informative than a correlated feature that is not selected.

![Coefficients and bootstrap stability](../../results/figs_outlier/fig3_coefficients_by_condition.png)

## 5. Why might the models behave this way?

I already had some evidence of correlated predictors from the coursework EDA, so I looked further into the structure of the data. My purpose was not to use PCA to improve the model, but to understand the results I had observed.

| Property | RAW | CLIP | DROP | CLEAN |
|---|---:|---:|---:|---:|
| Correlation: material flexibility and surface debris | .50 | .92 | — | .97 |
| Correlation: material flexibility and failure | .30 | .61 | — | .65 |
| Variance explained by PC1 | 59.0% | 64.6% | 64.4% | 65.4% |
| Condition number of numeric correlation matrix | 105 | 149 | 99 | 338 |

Only two cells out of 2,912 numeric cells changed the apparent correlation from about .97 to .50. So the outliers affected not only the fitted model but also my understanding of the dataset. The PCA and condition number results suggested that the numeric features contained considerable overlapping information. The DROP PCA is based on seven rather than eight numeric features.

![Correlation and PCA by treatment](../../results/figs_outlier/fig4_correlation_and_pca.png)

### Feature ablation from the main coursework

I wanted to include the following coursework results because they provide another way to look at redundancy. I removed individual predictors and groups of predictors, or added previously excluded predictors, and compared them with the original LR-L2 model using the same CV splits. The p-values below are the recorded corrected paired-test p-values, not adjusted for multiple ablation comparisons.

| Feature configuration | Mean CV AUC | Δ AUC | Corrected p |
|---|---:|---:|---:|
| all used features (8 num + season) | 0.9633 | +0.0000 | 1.000 |
| - inspection_season | 0.9270 | -0.0362 | 0.004 |
| + inspection_window | 0.9626 | -0.0007 | 0.564 |
| + inspector_id (categorical) | 0.9645 | +0.0012 | 0.575 |
| + inspector_id (numeric) | 0.9630 | -0.0003 | 0.824 |
| - material_flexibility | 0.9640 | +0.0008 | 0.472 |
| - structural_mass_ratio | 0.9646 | +0.0013 | 0.295 |
| - recent_precipitation | 0.9637 | +0.0004 | 0.652 |
| - infrastructure_age | 0.9639 | +0.0006 | 0.542 |
| - surface_debris | 0.9635 | +0.0003 | 0.844 |
| - vibration_exposure | 0.9644 | +0.0011 | 0.229 |
| - asset_density | 0.9636 | +0.0003 | 0.881 |
| - moisture_stress | 0.9641 | +0.0008 | 0.498 |
| - wet/mass cluster (precip, asset_density, mass_ratio) | 0.9643 | +0.0011 | 0.641 |
| - ageing cluster (age, debris) | 0.9647 | +0.0014 | 0.484 |

Removing any one numeric feature did not reduce mean AUC in this comparison. Removing three correlated numeric features together also gave a similar mean AUC. Removing inspection season, in contrast, produced a much larger reduction. This does not mean that every numeric feature is unimportant: removing features separately is different from removing all of them at once.

### Minimal models

I also wanted to see how much information a much smaller model could retain.

| Inputs | Mean CV AUC | Fold SD |
|---|---:|---:|
| All nine features | 0.9633 | 0.0201 |
| season + surface_debris | 0.9644 | 0.0210 |
| season + asset_density | 0.9588 | 0.0199 |
| season + debris + asset_density | 0.9674 | 0.0197 |
| season + PC1 of 8 numeric | 0.9645 | 0.0201 |

Season and surface debris alone gave a mean AUC close to the full model. Adding asset density gave a slightly higher mean AUC. Season and PC1 also performed similarly; the PCA transformation in this model was fitted within each training fold. I did not formally establish that any minimal model was better than the full model. These exploratory comparisons support the idea of redundancy, but they are not independent model-selection evidence.

## 6. Synthetic stress test

Two unusual values were not enough to tell me much about robustness at higher corruption rates. I therefore added artificial errors by replacing randomly selected material flexibility values with 91.16. The original two unusual values remained, and the total proportion of affected rows was increased to 2%, 5%, 10% or 20%, using five random seeds per synthetic rate. I repeated the four treatments for LR-L1, LR-L2 and Gradient Boosting. The corruption was introduced before cross-validation, so affected rows could appear in both training and validation. I did not isolate those two cases until Experiment C.

| Model / treatment | Real 0.55% | 2% | 5% | 10% | 20% |
|---|---:|---:|---:|---:|---:|
| LR-L1 / RAW | 0.9644 | 0.9648 | 0.9643 | 0.9645 | 0.9644 |
| LR-L1 / CLEAN | 0.9642 | 0.9643 | 0.9644 | 0.9644 | 0.9646 |
| LR-L1 / DROP | 0.9647 | 0.9647 | 0.9647 | 0.9647 | 0.9647 |
| LR-L1 / CLIP | 0.9646 | 0.9646 | 0.9644 | 0.9645 | 0.9643 |
| LR-L2 / RAW | 0.9604 | 0.9643 | 0.9635 | 0.9639 | 0.9636 |
| LR-L2 / CLEAN | 0.9633 | 0.9634 | 0.9635 | 0.9637 | 0.9638 |
| LR-L2 / DROP | 0.9640 | 0.9640 | 0.9640 | 0.9640 | 0.9640 |
| LR-L2 / CLIP | 0.9634 | 0.9638 | 0.9636 | 0.9638 | 0.9636 |
| GB / RAW | 0.9689 | 0.9702 | 0.9693 | 0.9686 | 0.9692 |
| GB / CLEAN | 0.9700 | 0.9698 | 0.9687 | 0.9680 | 0.9695 |
| GB / DROP | 0.9687 | 0.9687 | 0.9687 | 0.9687 | 0.9687 |
| GB / CLIP | 0.9689 | 0.9702 | 0.9693 | 0.9686 | 0.9692 |

The result I found most interesting was that the RAW LR-L2 mean AUC did not decrease monotonically as the corruption rate increased. It was .9604 with the two original outliers, but .9643 at 2% corruption. One possible explanation is that more training folds contain corrupted values at higher rates, allowing the model to down-weight the unreliable feature. This does not mean that adding errors improves the model in general.

CLEAN also maintained a similar AUC, but its material flexibility coefficient fell from +.434 at the original rate to −.258 at 20% corruption. Even the imputation procedure did not preserve the coefficient when a large part of the feature was affected. The experiment did not examine other types of errors or rates beyond 20%.

![Synthetic stress test](../../results/figs_outlier/fig5_synthetic_stress_test.png)

## 7. Why did I introduce Experiments A, B and C?

After the initial experiments I still wanted to check three things: whether deleting rows was a better treatment, whether AUC was hiding poor probability estimates, and whether adding a redundant feature really helped under corruption.

### Experiment A — DELETE

I had already tried removing the whole feature, but I had not tried deleting the observations containing the outliers. For DELETE, I fitted the IQR fence inside each training fold and removed rows outside it. I left validation rows unchanged. The other four conditions and all five model configurations were kept as before.

| Mean CV metric (LR-L2) | RAW | DELETE | CLEAN | CLIP | DROP |
|---|---:|---:|---:|---:|---:|
| ROC AUC (higher is better) | .9604 | .9556 | .9633 | .9634 | .9640 |
| Brier score (lower is better) | .0670 | .0708 | .0654 | .0653 | .0647 |
| Log-loss (lower is better) | .2500 | .2754 | .2350 | .2347 | .2331 |

DELETE tended to give worse LR-L2 results than CLEAN. However, none of the 150 corrected comparisons (50 per metric, Holm applied within each metric) were significant. For LR-L2, DELETE − CLEAN gave an AUC difference of −.0076 (95% CI [−.0213, +.0061], corrected p = .27), a Brier difference of +.0053 (CI [−.0037, +.0143]) and a log-loss difference of +.040 (CI [−.036, +.117]).

The AUC difference was concentrated in the 16 folds containing at least one outlier in validation. When both outliers were in validation, the training data for DELETE and CLEAN were the same; only the treatment of the validation values differed. When both outliers were in training, the mean AUC difference was only +.00002.

This relates to the behaviour I found earlier. Deleting the outliers from training does not protect the model from encountering them at inference time. CLEAN, on the other hand, includes an inference-time cleaning rule. I did not test a DELETE pipeline with an additional scoring-time fence, so I cannot conclude that deleting rows is generally worse than imputation. The comparison is between complete pipelines, not just training-row treatments.

![DELETE comparison](../../results/figs_outlier/figA_delete_condition_three_metrics.png)

### Experiment B — Calibration

I realised that AUC alone could not tell me everything about a prediction. Two models can rank observations similarly but give very different probabilities. I therefore added Brier score, log-loss, calibration slope, intercept and expected calibration error (ECE, 10 bins).

Each observation has one out-of-fold prediction per CV repeat. I calculated the calibration statistics within each repeat and then summarised the ten repeats, rather than pooling repeated predictions as if all 3,640 predictions were independent.

| LR-L2 calibration metric | RAW | DELETE | CLEAN | CLIP | DROP |
|---|---:|---:|---:|---:|---:|
| Slope | .98 | .88 | 1.02 | 1.03 | 1.04 |
| Intercept | −.04 | −.12 | .00 | .00 | .01 |
| ECE | .033 | .035 | .031 | .032 | .029 |

The two unusual observations were particularly interesting. Under DELETE, the model gave them very high failure probabilities even though neither block had failed.

| Row | Mean P(failure), RAW | Mean P(failure), DELETE | Share of DELETE LR-L2 total OOF log-loss |
|---|---:|---:|---:|
| 87 | .41 | .979 | 7.7% |
| 235 | .48 | .988 | 7.1% |

Together, these two rows accounted for about 14.8% of the log-loss although they represented only 0.55% of the data. Under CLEAN and DROP their mean probabilities were at most .064. I could easily have missed the extent of this overconfidence by looking only at AUC.

Gradient Boosting also had the highest AUC but poorer calibration than Logistic Regression in these experiments. Both tree configurations had slopes around .26–.27; about 65% of Decision Tree and 59% of Gradient Boosting out-of-fold predictions were exactly 0 or 1. Their absolute log-loss values are sensitive to the probability clipping constant (10⁻¹⁵). The calibration slope, intercept and ECE differences are descriptive, not formally tested. Brier and log-loss reflect both discrimination and calibration.

![Reliability diagrams](../../results/figs_outlier/figB1_reliability_diagrams.png)

![Predictions for the two unusual rows](../../results/figs_outlier/figB2_corrupted_rows_predictions.png)

### Experiment C — Redundancy ablation

At this point, feature redundancy was still a possible explanation rather than something I had directly tested under controlled corruption. I designed an experiment with LR-L2 and three configurations:

| Configuration | Inputs |
|---|---|
| F1 | All nine original predictors used in the final model |
| F2 | Inspection season and material flexibility |
| F3 | Inspection season, material flexibility and surface debris |

F2 and F3 differ by only one feature. I wanted to see whether adding surface debris, which was highly correlated with material flexibility, would help the model deal with corrupted values.

I removed the two original unusual rows to create a reference sample of 362 observations, then regenerated the 5-fold × 10-repeat stratified splits. This is different from the 364-row experiments above, so the baselines should not be compared directly. I introduced the same artificial error value at rates of 0.55%, 2%, 5%, 10% and 20%, with five seeds per rate and matched corruption masks across configurations. I separated corruption into training-only, inference-only and both. Preprocessing was fitted on training folds and the LR-L2 hyperparameters remained fixed.

| Clean baseline | AUC | Brier | Log-loss | Material flexibility coefficient |
|---|---:|---:|---:|---:|
| F1 | .9627 | .0660 | .2380 | .46 |
| F2 | .9591 | .0748 | .2538 | 2.13 |
| F3 | .9635 | .0692 | .2396 | .51 |

Even before introducing corruption, F3 with three features had a similar mean AUC to F1 with nine. I calculated the difference from each configuration's own clean baseline on the same fold. The tables below contain mean differences across folds and corruption seeds; a negative ΔAUC indicates worse ranking performance.

#### Train-only corruption — ΔAUC

| Rate | F1 | F2 | F3 |
|---|---:|---:|---:|
| 0.55% | +0.0000 | -0.0150 | +0.0005 |
| 2.00% | -0.0000 | -0.0288 | +0.0006 |
| 5.00% | +0.0000 | -0.0396 | +0.0006 |
| 10.00% | -0.0000 | -0.0330 | +0.0007 |
| 20.00% | -0.0000 | -0.0304 | +0.0006 |

#### Inference-only corruption — ΔAUC

| Rate | F1 | F2 | F3 |
|---|---:|---:|---:|
| 0.55% | -0.0048 | -0.0060 | -0.0053 |
| 2.00% | -0.0130 | -0.0166 | -0.0143 |
| 5.00% | -0.0338 | -0.0412 | -0.0360 |
| 10.00% | -0.0656 | -0.0843 | -0.0707 |
| 20.00% | -0.1160 | -0.1603 | -0.1244 |

#### Both corruption — ΔAUC

| Rate | F1 | F2 | F3 |
|---|---:|---:|---:|
| 0.55% | -0.0013 | -0.0210 | -0.0012 |
| 2.00% | -0.0010 | -0.0408 | -0.0006 |
| 5.00% | -0.0005 | -0.0482 | -0.0001 |
| 10.00% | -0.0006 | -0.0451 | +0.0001 |
| 20.00% | -0.0003 | -0.0494 | +0.0004 |


When corruption was present during training, F2 lost more AUC than F1 or F3. The mean training-only AUC loss at 5% was .0396 for F2, while F1 and F3 remained close to their original values. However, I wanted to check whether this difference was statistically detectable, rather than relying only on mean AUC.

I used corrected paired difference-in-differences tests on the 50 fold-level changes averaged over corruption seeds. I compared F3 with F2 and F1 with F3. Holm correction was applied to the 30 comparisons per metric.

| F3 vs F2 comparison | Statistical finding |
|---|---|
| Brier and log-loss, training-only and both | Significant after Holm at every rate |
| Log-loss, training-only at 5% | Difference in changes −.162, 95% CI [−.222, −.103] |
| AUC across all scenarios and rates | Only both at 20% significant after Holm (p = .046) |
| Inference-only log-loss | Significant after Holm at rates ≥ 2% |
| Inference-only AUC and Brier | No significant comparisons after Holm |

F1 vs F3 had no significant comparisons for any metric, scenario or rate. I found clearer evidence for protection of probability quality than for AUC.

When corruption occurred only during inference, the result was different. All three models lost considerable AUC at high corruption rates. At 20%, F3's log-loss increased by .96 while F2's increased by 4.19. Adding surface debris helped limit overconfidence, but it did not reliably protect ranking. The model was trained on clean data and had no reason to learn that material flexibility could become unreliable.

I also checked the coefficients. Under training-only corruption, the material flexibility coefficient decreased in all three configurations. For F1, it was about one quarter of its baseline value at 0.55% and approximately zero from 2% onwards. F3 followed a similar pattern. F2 decreased from 2.13 to around .2 from 5% onwards. At 0.55%, F2's coefficient was 1.62 ± 1.03 across folds and seeds. The inference-only coefficients, in contrast, remained the same as the clean baseline because the training data were unchanged.

![Redundancy and corruption: predictive metrics](../../results/figs_outlier/figC1_redundancy_ablation_metrics.png)

![Coefficient changes under corruption](../../results/figs_outlier/figC2_coefficient_vs_corruption.png)

These experiments gave me more direct evidence for my explanation. A redundant predictor can help maintain predictive performance under some training-time corruption conditions, but this does not guarantee stable coefficients or reliable ranking when corrupted values first appear at inference time.

## 8. Checking the data again

Much of my study depended on the assumption that the two values of 91.16 were errors. However, an unusual value is not necessarily an incorrect value. I returned to the original observations to check whether there was stronger evidence than the histogram alone.

I fitted a simple linear regression between surface debris and material flexibility using the 362 in-fence training rows. The fitted relationship was approximately `material_flexibility = 1.27 + 3.35 × surface_debris`, with correlation .971 and residual standard deviation .645.

| Row | Recorded flexibility | Surface debris | Estimated flexibility | Standardised residual |
|---|---:|---:|---:|---:|
| 87 | 91.1579 | 8.96 | 31.2924 | 92.8 |
| 235 | 91.1579 | 9.19 | 32.0706 | 91.6 |

The largest standardised residual among the 362 in-fence observations was about 4.5. All other numeric features of the two unusual rows were between the 8th and 66th percentiles. Both were winter inspections and non-failures, but they were recorded by different inspectors and in different time windows.

I also wondered whether the identical stored values (91.1579130126406) might indicate a copying error. However, 38 other values in this feature occurred more than once among the in-fence rows, accounting for about 22% of those rows. I therefore did not consider the duplication itself to be evidence of a recording error. The ratios of the recorded values to the estimated values were also different (2.91 and 2.84), so one common multiplicative scale error would not explain both exactly.

![Cross-feature data quality investigation](../../results/figs_quality/fig_data_quality.png)

This is stronger evidence that these are suspected gross errors, but I cannot determine their true values or how the errors arose without the original data source.

### Median vs regression imputation

Since surface debris could predict material flexibility quite well, I wanted to see whether regression imputation would work better than median imputation. The estimated values were 31.29 and 32.07, compared with a full-training median of 31.94. For cross-validation I fitted the regression and median independently inside each training fold.

| Model | Median AUC | Regression AUC | Δ AUC | Holm p |
|---|---:|---:|---:|---:|
| LR-L1 | 0.964200 | 0.964200 | +0.000000 | 1.000 |
| LR-L2 | 0.963275 | 0.963243 | -0.000032 | 1.000 |
| DT | 0.945074 | 0.945090 | +0.000017 | 1.000 |
| NN | 0.966607 | 0.966606 | -0.000001 | 1.000 |
| GB | 0.969999 | 0.969823 | -0.000177 | 1.000 |

The largest absolute mean AUC difference was approximately .00018. None of the 15 tests across AUC, Brier and log-loss were significant after Holm correction. I kept median imputation because it was simpler and I did not find evidence of an advantage from regression imputation here. This does not rule out an advantage on data with more missing values or different error locations.

## 9. Methodology and limitations

I also revisited the main coursework methodology. Initially, the IQR fence was calculated on the whole training partition before CV. The updated code fits the fence within each training fold, bootstrap sample and random re-split. The historical audit recorded unchanged main fold AUCs after this correction. The 300 random re-splits also now fit their own preprocessing instead of reusing a fence from the designated training partition.

The original EDA accessed the full dataset, including the test labels. I later repeated the EDA using only the training partition and found support for the same feature and cleaning decisions. For example, the training-only chi-square p-values for inspection window and inspector ID were .36 and .44, respectively. However, repeating the analysis cannot undo the original exposure to the test data. I do not claim that the original test partition was completely untouched throughout the project.

Other points that limit the conclusions:

- There are only two original suspected errors, in one variable, both on non-failing blocks. Different labels or different error mechanisms could give different results.
- Failure to reject a null hypothesis is not proof that the treatments are equivalent. The corrected tests are approximate and power is limited. The hyperparameters and some hypotheses were chosen through exploration of the same training data.
- The original hyperparameters were selected under CLEAN with the full feature set. I did not retune each treatment or each reduced model; this study compares fixed model configurations.
- Synthetic corruption replaces values with a single extreme number, independently of the label. It does not represent all possible measurement errors. Experiment C uses a different reference sample and examines LR-L2 only.
- Standardised coefficients describe conditional associations in the fitted model. They do not establish causal effects or uniquely determine how the model uses correlated information. Coefficient changes under corruption need to be interpreted alongside changes in feature scaling.
- Not all IQR fence hits are necessarily errors. The training data also contain three flagged structural mass ratio values and 27 moisture stress values. I did not apply the same cleaning rule to these features because their distributions did not provide the same evidence of isolated gross errors.
- The calibration comparisons of slope, intercept and ECE are descriptive. Absolute log-loss for probabilities at 0 or 1 depends on the clipping constant.

## 10. Reproducing the experiments

The numerical tables in this report use the saved CSV and JSON outputs in the repository. The main coursework and supplementary scripts are documented in the [README](../../README.md). Run them in the listed order from the repository root using a new output directory. The historical report recorded a fresh-checkout audit, but the audit runner, poster-number checking script and file-by-file comparison CSV are not included in the current archive. I therefore do not present them as currently available reproducibility tools.

The L1 SAGA solver has no explicitly set `random_state`. Small differences in L1 coefficients, predictions and test statistics can occur between runs, so exact bitwise reproduction is not guaranteed. Package versions are recorded in `requirements.txt`. Pre-generated poster figures and generated supplementary figures are available under `results/`.

| Analysis | Source code (relative to repository root) | Saved results |
|---|---|---|
| Feature ablation | `src/final.py` | `ablations.csv` |
| Minimal models and PCA | `src/extra.py` | `summary.json` |
| Outlier treatments, bootstrap and stress test | `exploratory/experiments/outlier_sensitivity/outlier_sensitivity.py` | `outlier_cv_results.csv`, `outlier_fold_auc.csv`, `outlier_pairwise_tests.csv`, `outlier_coef_stability.csv`, `outlier_stress_test.csv`, `outlier_summary.json` |
| Fold-level mechanism | `exploratory/experiments/outlier_sensitivity/outlier_mechanism.py` | `outlier_mechanism_folds.csv`, `outlier_mechanism_summary.json` |
| DELETE, calibration and redundancy ablation | `exploratory/experiments/outlier_extension/outlier_extension.py` | `outlier_ext_fold_metrics.csv`, `outlier_ext_pairwise_tests.csv`, `outlier_ext_calibration.csv`, `outlier_ext_corrupt_rows.csv`, `outlier_ext_redundancy.csv`, `outlier_ext_redundancy_tests.csv`, `outlier_ext_summary.json`, `outlier_ext_oof.npz` |
| Data quality | `exploratory/experiments/data_quality/data_quality.py` | `data_quality_summary.json`, `data_quality_flagged_rows.csv`, `data_quality_duplicates.csv` |
| Imputation comparison | `exploratory/experiments/data_quality/imputation_check.py` | `imputation_check_folds.csv`, `imputation_check_tests.csv`, `imputation_check_summary.json` |
| Supplementary figures | `outlier_figures.py`, `outlier_ext_figures.py`, `data_quality.py` (in the experiment directories above) | `figs_outlier/`, `figs_quality/` |

## 11. What I learned from this study

At the beginning, I only wanted to know which way of dealing with two outliers would give better predictive performance. I was surprised that the observed differences in AUC were so small, even when I removed the entire feature. I then looked at individual folds, coefficients and the structure of the dataset to understand why.

The experiments suggested that correlated features can sometimes allow a model to retain its predictive performance by using another source of similar information. But the coefficients can change considerably even when AUC stays similar. The controlled corruption experiment helped me see where this explanation was supported and where it was not: the benefit was clearer for training-time corruption and probability metrics, not for ranking under inference-time corruption.

The main thing I learned is that a model can make accurate predictions without necessarily providing a stable explanation for those predictions. Data cleaning can matter for interpretation even when its effect on a predictive metric is small.

