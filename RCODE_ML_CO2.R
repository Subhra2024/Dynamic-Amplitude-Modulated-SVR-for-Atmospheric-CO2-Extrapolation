# ==============================================================================
# COMPREHENSIVE DAM-SVR HYBRID FRAMEWORK, ABLATION & BASELINES
# Dataset: Mauna Loa Atmospheric CO2 (1959-1997)
# ==============================================================================

library(tidyverse)
library(e1071)
library(randomForest)
library(xgboost)
library(kernlab)
library(glmnet)
library(Metrics)
library(patchwork)
library(viridis)
library(knitr)

set.seed(42) # Strict reproducibility across all estimators

# Create output directory for clean standalone publication figures
dir.create("R_Outputs", showWarnings = FALSE)

# ==============================================================================
# 1. DATASET & FEATURE ENGINEERING
# ==============================================================================
data(co2)

# Constructing dataset from time-series object (Jan 1959 - Dec 1997, N = 468)
dataset <- data.frame(
  t     = as.numeric(time(co2)),
  y     = as.numeric(co2),
  month = factor(as.integer(cycle(co2)), levels = 1:12) # Used strictly for polar plotting
)

# Harmonic Feature Projections (Phi_t) - Mapped to first and second Fourier harmonics
dataset$sin12 <- sin(2 * pi * dataset$t)
dataset$cos12 <- cos(2 * pi * dataset$t)
dataset$sin6  <- sin(4 * pi * dataset$t)
dataset$cos6  <- cos(4 * pi * dataset$t)

# Chronological Partitioning (1991 Boundary)
train_df <- dataset %>% filter(t < 1991)
test_df  <- dataset %>% filter(t >= 1991)

# ==============================================================================
# 2. PROPOSED DAM-SVR HYBRID (OURS) & UNMODULATED ABLATION
# ==============================================================================

# Step 2a: Quadratic Macroscopic Trend Extraction
trend_model  <- lm(y ~ t + I(t^2), data = train_df)
train_df$T_t <- predict(trend_model, newdata = train_df)
test_df$T_t  <- predict(trend_model, newdata = test_df)

# Extract non-stationary residuals
train_df$R_t <- train_df$y - train_df$T_t

# Step 2b: Dynamic Amplitude-Modulation (DAM) Envelope Fitting
raw_abs_res <- abs(train_df$R_t)
ma_envelope <- as.numeric(stats::filter(raw_abs_res, rep(1 / 12, 12), sides = 2))

# Carry nearest valid boundary values to edge observations without a full 12-month window
valid_idx   <- which(!is.na(ma_envelope))
first_valid <- ma_envelope[valid_idx[1]]
last_valid  <- ma_envelope[valid_idx[length(valid_idx)]]
ma_envelope[seq_len(valid_idx[1] - 1)] <- first_valid
ma_envelope[seq(valid_idx[length(valid_idx)] + 1, length(ma_envelope))] <- last_valid

train_df$ma_envelope <- ma_envelope

# Fit linear model relative to the base year of 1959
env_model <- lm(ma_envelope ~ I(t - 1959), data = train_df)
alpha_0   <- as.numeric(coef(env_model)[1])
alpha_1   <- as.numeric(coef(env_model)[2])
lambda    <- alpha_1 / alpha_0

# Generate normalized scaling factor (A_t) and amplitude-normalized residuals
train_df$A_t    <- 1 + lambda * (train_df$t - 1959)
test_df$A_t     <- 1 + lambda * (test_df$t - 1959)
train_df$R_norm <- train_df$R_t / train_df$A_t

# Step 2c: 5-Fold Cross-Validation Grid Search for DAM-SVR (normalized residuals)
folds      <- cut(seq_len(nrow(train_df)), breaks = 5, labels = FALSE)
c_grid     <- c(1, 5, 10, 20, 50)
gamma_grid <- c(0.01, 0.05, 0.1, 0.2, 0.5)

cv_results <- data.frame(C = numeric(), Gamma = numeric(), Mean_RMSE = numeric())
best_rmse  <- Inf

for (C in c_grid) {
  for (g in gamma_grid) {
    cv_err <- numeric(5)
    for (f in 1:5) {
      val_idx  <- which(folds == f)
      cv_train <- train_df[-val_idx, ]
      cv_val   <- train_df[val_idx, ]
      fit_cv   <- svm(
        R_norm ~ sin12 + cos12 + sin6 + cos6,
        data   = cv_train,
        kernel = "radial",
        cost   = C,
        gamma  = g
      )
      cv_err[f] <- rmse(cv_val$R_norm, predict(fit_cv, newdata = cv_val))
    }
    mean_err   <- mean(cv_err)
    cv_results <- rbind(cv_results, data.frame(C = C, Gamma = g, Mean_RMSE = mean_err))
    if (mean_err < best_rmse) {
      best_rmse  <- mean_err
      best_C     <- C
      best_gamma <- g
    }
  }
}

# Final DAM-SVR Training & Out-of-Sample Inference
svr_final <- svm(
  R_norm ~ sin12 + cos12 + sin6 + cos6,
  data   = train_df,
  kernel = "radial",
  cost   = best_C,
  gamma  = best_gamma
)
test_df$pred_Hybrid <- test_df$T_t + (test_df$A_t * predict(svr_final, newdata = test_df))

# Ablation Reference: Quadratic Trend + Harmonic SVR without DAM scaling (A_t = 1)
best_rmse_nodam <- Inf
for (C in c_grid) {
  for (g in gamma_grid) {
    cv_err_nodam <- numeric(5)
    for (f in 1:5) {
      val_idx  <- which(folds == f)
      cv_train <- train_df[-val_idx, ]
      cv_val   <- train_df[val_idx, ]
      fit_cv   <- svm(
        R_t ~ sin12 + cos12 + sin6 + cos6,
        data   = cv_train,
        kernel = "radial",
        cost   = C,
        gamma  = g
      )
      cv_err_nodam[f] <- rmse(cv_val$R_t, predict(fit_cv, newdata = cv_val))
    }
    mean_err_nodam <- mean(cv_err_nodam)
    if (mean_err_nodam < best_rmse_nodam) {
      best_rmse_nodam  <- mean_err_nodam
      best_C_nodam     <- C
      best_gamma_nodam <- g
    }
  }
}

svr_nodam <- svm(
  R_t ~ sin12 + cos12 + sin6 + cos6,
  data   = train_df,
  kernel = "radial",
  cost   = best_C_nodam,
  gamma  = best_gamma_nodam
)
test_df$pred_NoDAM <- test_df$T_t + predict(svr_nodam, newdata = test_df)

# ==============================================================================
# 3. BASELINE MODELS
# ==============================================================================
train_features <- as.matrix(train_df[, c("t", "sin12", "cos12", "sin6", "cos6")])
test_features  <- as.matrix(test_df[, c("t", "sin12", "cos12", "sin6", "cos6")])
train_y        <- train_df$y

# Baseline 1: Elastic Net (alpha = 0.5, 10-fold CV for lambda.min)
cv_elnet <- cv.glmnet(train_features, train_y, alpha = 0.5, nfolds = 10)
test_df$pred_ElasticNet <- as.numeric(predict(cv_elnet, s = "lambda.min", newx = test_features))

# Baseline 2: Random Forest (500 trees)
rf_model <- randomForest(x = train_features, y = train_y, ntree = 500)
test_df$pred_RF <- as.numeric(predict(rf_model, newdata = test_features))

# Baseline 3: XGBoost (eta = 0.08, max_depth = 4, nrounds = 150)
xgb_model <- xgboost(
  data    = train_features,
  label   = train_y,
  nrounds = 150,
  params  = list(objective = "reg:squarederror", max_depth = 4, eta = 0.08),
  verbose = 0
)
test_df$pred_XGB <- as.numeric(predict(xgb_model, newdata = test_features))

# Baseline 4: Gaussian Process Regression (RBF kernel)
gpr_model <- gausspr(x = train_features, y = train_y, kernel = "rbfdot")
test_df$pred_GPR <- as.numeric(predict(gpr_model, newdata = test_features))

# ==============================================================================
# 4. SUMMARY TABLES
# ==============================================================================

# Table 1: Top 5 CV Grid Search Configurations for DAM-SVR
cat("\n--- TABLE 1: DAM-SVR Hyperparameter Grid Search (Top 5) ---\n")
top_cv <- cv_results %>% arrange(Mean_RMSE) %>% head(5)
print(kable(top_cv, digits = 4, align = "c"))

# Table 2: Out-of-Sample Extrapolation & Ablation Performance (t >= 1991)
model_cols   <- c("pred_Hybrid", "pred_NoDAM", "pred_ElasticNet", "pred_XGB", "pred_RF", "pred_GPR")
model_labels <- c(
  "DAM-SVR (Proposed)",
  "Quadratic Trend + Harmonic SVR (A_t = 1)",
  "Elastic Net",
  "XGBoost",
  "Random Forest",
  "GPR"
)

metrics_summary <- map2_dfr(model_cols, model_labels, function(col_name, label) {
  preds <- test_df[[col_name]]
  data.frame(
    Model = label,
    RMSE  = rmse(test_df$y, preds),
    MAE   = mae(test_df$y, preds),
    MAPE  = mape(test_df$y, preds) * 100
  )
})

cat("\n--- TABLE 2: Out-of-Sample Extrapolation & Ablation (t >= 1991) ---\n")
print(kable(metrics_summary %>% arrange(RMSE), digits = 4, align = "c"))

# Table 3: Estimated Trend and Amplitude-Envelope Parameters (t < 1991)
cat("\n--- TABLE 3: Trend and Amplitude-Envelope Parameters ---\n")
physical_params <- data.frame(
  Parameter = c(
    "Linear coefficient (beta_1)",
    "Trend acceleration (2 * beta_2)",
    "Baseline envelope (alpha_0)",
    "Envelope slope (alpha_1)",
    "Normalized expansion (lambda)"
  ),
  Value = c(
    as.numeric(coef(trend_model)[2]),
    2 * as.numeric(coef(trend_model)[3]),
    alpha_0,
    alpha_1,
    lambda
  ),
  Interpretation = c(
    "Uncentered quadratic linear term (ppm/yr)",
    "Second-derivative trend rate (ppm/yr^2)",
    "Fitted 1959 seasonal half-amplitude (ppm)",
    "Annual linear envelope growth (ppm/yr)",
    "Ratio alpha_1 / alpha_0 (yr^-1)"
  )
)
print(kable(physical_params, digits = 6, align = "l"))

# ==============================================================================
# 5. PUBLICATION FIGURES (CLEAN, NON-OVERLAPPING EXPORTS)
# ==============================================================================

model_levels <- c(
  "Observed",
  "DAM-SVR (Proposed)",
  "Quadratic Trend + Harmonic SVR (A_t = 1)",
  "Elastic Net",
  "GPR",
  "XGBoost",
  "Random Forest"
)

model_colors <- c(
  "Observed"                               = "#000000",
  "DAM-SVR (Proposed)"                     = "#D32F2F",
  "Quadratic Trend + Harmonic SVR (A_t = 1)" = "#00838F",
  "Elastic Net"                            = "#1976D2",
  "GPR"                                    = "#7B1FA2",
  "XGBoost"                                = "#388E3C",
  "Random Forest"                          = "#F57C00"
)

model_linetypes <- c(
  "Observed"                               = "solid",
  "DAM-SVR (Proposed)"                     = "solid",
  "Quadratic Trend + Harmonic SVR (A_t = 1)" = "longdash",
  "Elastic Net"                            = "dashed",
  "GPR"                                    = "dotdash",
  "XGBoost"                                = "dotted",
  "Random Forest"                          = "twodash"
)

# ------------------------------------------------------------------------------
# FIG 1: Structural Decomposition on Training Set (1959 - 1990)
# ------------------------------------------------------------------------------
p1a <- ggplot(train_df, aes(x = t)) +
  geom_line(aes(y = y), color = "grey65", linewidth = 0.6) +
  geom_line(aes(y = T_t), color = "#D32F2F", linewidth = 1.1) +
  theme_minimal(base_size = 11) +
  theme(plot.title = element_text(face = "bold", size = 11)) +
  labs(
    title = "A. Quadratic Macro-Trend Fit",
    x     = "",
    y     = expression(CO[2] ~ "(ppm)")
  )

p1b <- ggplot(train_df, aes(x = t)) +
  geom_line(aes(y = abs(R_t)), color = "grey65", linewidth = 0.6) +
  geom_line(aes(y = alpha_0 + alpha_1 * (t - 1959)), color = "#2E7D32", linewidth = 1.1) +
  theme_minimal(base_size = 11) +
  theme(plot.title = element_text(face = "bold", size = 11)) +
  labs(
    title = "B. Seasonal Residual Envelope",
    x     = "Timeline (Years)",
    y     = "Absolute Residual (ppm)"
  )

plot_mechanics <- (p1a / p1b) +
  plot_annotation(
    title = "Structural Decomposition of DAM-SVR (Training Partition: 1959-1990)",
    theme = theme(plot.title = element_text(face = "bold", size = 13))
  )

ggsave(
  filename = "R_Outputs/fig1_mechanics.png",
  plot     = plot_mechanics,
  width    = 8.5,
  height   = 6.5,
  dpi      = 300,
  bg       = "white"
)

# ------------------------------------------------------------------------------
# FIG 2: Multi-Model Out-of-Sample Extrapolation (t >= 1991)
# ------------------------------------------------------------------------------
extrap_data <- test_df %>%
  select(t, y, pred_Hybrid, pred_NoDAM, pred_ElasticNet, pred_GPR, pred_XGB, pred_RF) %>%
  rename(
    `Observed`                               = y,
    `DAM-SVR (Proposed)`                     = pred_Hybrid,
    `Quadratic Trend + Harmonic SVR (A_t = 1)` = pred_NoDAM,
    `Elastic Net`                            = pred_ElasticNet,
    `GPR`                                    = pred_GPR,
    `XGBoost`                                = pred_XGB,
    `Random Forest`                          = pred_RF
  ) %>%
  pivot_longer(cols = -t, names_to = "Model", values_to = "ppm") %>%
  mutate(Model = factor(Model, levels = model_levels))

plot_trajectories <- ggplot() +
  geom_line(
    data      = train_df %>% filter(t >= 1982),
    aes(x = t, y = y),
    color     = "grey70",
    linewidth = 0.8
  ) +
  geom_line(
    data      = extrap_data,
    aes(x = t, y = ppm, color = Model, linetype = Model),
    linewidth = 1.0
  ) +
  geom_vline(
    xintercept = 1991,
    linetype   = "dashed",
    color      = "#D32F2F",
    linewidth  = 0.8
  ) +
  annotate(
    "text",
    x        = 1991,
    y        = 342,
    label    = "Extrapolation Cutoff (1991)",
    angle    = 90,
    vjust    = -0.6,
    hjust    = 0,
    color    = "grey25",
    size     = 3.3,
    fontface = "italic"
  ) +
  scale_color_manual(values = model_colors, drop = FALSE) +
  scale_linetype_manual(values = model_linetypes, drop = FALSE) +
  scale_y_continuous(limits = c(335, 375), breaks = seq(335, 375, by = 10)) +
  theme_minimal(base_size = 11) +
  theme(
    plot.title       = element_text(face = "bold", size = 13),
    legend.position  = "bottom",
    legend.box       = "horizontal",
    panel.grid.minor = element_blank()
  ) +
  guides(color = guide_legend(nrow = 2), linetype = guide_legend(nrow = 2)) +
  labs(
    title    = "Out-of-Sample Extrapolation Comparison (t >= 1991)",
    x        = "Timeline (Years)",
    y        = expression(Atmospheric ~ CO[2] ~ "(ppm)"),
    color    = "Model:",
    linetype = "Model:"
  )

ggsave(
  filename = "R_Outputs/fig2_extrapolation.png",
  plot     = plot_trajectories,
  width    = 8.5,
  height   = 5.8,
  dpi      = 300,
  bg       = "white"
)

# ------------------------------------------------------------------------------
# FIG 3: Out-of-Sample Error Diagnostics (t >= 1991)
# ------------------------------------------------------------------------------
error_model_levels <- setdiff(model_levels, "Observed")

test_residuals <- test_df %>%
  mutate(
    `DAM-SVR (Proposed)`                     = y - pred_Hybrid,
    `Quadratic Trend + Harmonic SVR (A_t = 1)` = y - pred_NoDAM,
    `Elastic Net`                            = y - pred_ElasticNet,
    `GPR`                                    = y - pred_GPR,
    `XGBoost`                                = y - pred_XGB,
    `Random Forest`                          = y - pred_RF
  ) %>%
  select(
    t, month,
    `DAM-SVR (Proposed)`,
    `Quadratic Trend + Harmonic SVR (A_t = 1)`,
    `Elastic Net`,
    `GPR`,
    `XGBoost`,
    `Random Forest`
  ) %>%
  pivot_longer(cols = -c(t, month), names_to = "Model", values_to = "Error") %>%
  mutate(Model = factor(Model, levels = error_model_levels))

p3a <- ggplot(test_residuals, aes(x = Error, fill = Model)) +
  geom_density(alpha = 0.35, color = "white", linewidth = 0.4) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "black", linewidth = 0.8) +
  scale_fill_manual(values = model_colors, drop = FALSE) +
  theme_minimal(base_size = 11) +
  theme(
    legend.position = "none",
    plot.title      = element_text(face = "bold", size = 11)
  ) +
  labs(
    title = "A. Prediction Error Density",
    x     = "Prediction Error (ppm)",
    y     = "Density"
  )

seasonal_error <- test_residuals %>%
  group_by(Model, month, .drop = FALSE) %>%
  summarize(Mean_Abs_Error = mean(abs(Error)), .groups = "drop")

p3b <- ggplot(seasonal_error, aes(x = month, y = Mean_Abs_Error, group = Model, color = Model)) +
  geom_polygon(fill = NA, linewidth = 1.0) +
  coord_polar() +
  scale_color_manual(values = model_colors, drop = FALSE) +
  theme_minimal(base_size = 11) +
  theme(
    legend.position = "none",
    plot.title      = element_text(face = "bold", size = 11),
    axis.text.y     = element_text(size = 8)
  ) +
  labs(
    title = "B. Monthly Mean Absolute Error",
    x     = "Month of Year",
    y     = "MAE (ppm)"
  )

legend_plot <- ggplot(seasonal_error, aes(x = month, y = Mean_Abs_Error, color = Model)) +
  geom_line(linewidth = 1.2) +
  scale_color_manual(values = model_colors, drop = FALSE) +
  theme_minimal(base_size = 11) +
  theme(legend.position = "bottom") +
  guides(color = guide_legend(nrow = 2)) +
  labs(color = "Model:")

shared_legend <- cowplot::get_legend(legend_plot)

plot_diagnostics <- cowplot::plot_grid(
  cowplot::plot_grid(p3a, p3b, ncol = 2, rel_widths = c(1.15, 1)),
  shared_legend,
  ncol        = 1,
  rel_heights = c(1, 0.16)
)

ggsave(
  filename = "R_Outputs/fig3_diagnostics.png",
  plot     = plot_diagnostics,
  width    = 9.5,
  height   = 5.6,
  dpi      = 300,
  bg       = "white"
)

