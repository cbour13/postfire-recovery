# Random-effects stage 2 with metafor (the cross-check run by analysis/stage2_re.py).
# Usage: Rscript metafor_check.R data.csv out_prefix term1 term2 ...
# data.csv has yi, sei, cl (inference cluster) and the moderators.
# REML tau^2, Knapp-Hartung tests (test = "knha"), and CR2 with
# Bell-McCaffrey (Satterthwaite) df from clubSandwich on the rma object.
#
# References (docs/references_checked.md):
#   Knapp, G., & Hartung, J. (2003). Improved tests for a random effects meta-regression with a
#     single covariate. Statistics in Medicine, 22(17), 2693–2710.
#     https://doi.org/10.1002/sim.1482
#   Viechtbauer, W. (2010). Conducting meta-analyses in R with the metafor package. Journal of
#     Statistical Software, 36(3), 1–48. https://doi.org/10.18637/jss.v036.i03
args <- commandArgs(trailingOnly = TRUE)
suppressMessages({library(metafor); library(clubSandwich)})
d <- read.csv(args[1])
mods <- reformulate(args[3:length(args)])
fit <- rma(yi = yi, sei = sei, mods = mods, data = d, method = "REML", test = "knha",
           control = list(REMLf = TRUE))
f17 <- function(v) sprintf("%.17g", v)
coefs <- data.frame(term = rownames(fit$beta), beta = f17(fit$beta[, 1]), se = f17(fit$se),
                    t = f17(fit$zval), df = f17(fit$ddf), p = f17(fit$pval),
                    ci_lo = f17(fit$ci.lb), ci_hi = f17(fit$ci.ub))
ct <- coef_test(fit, vcov = "CR2", cluster = d$cl, test = "Satterthwaite")
cs <- data.frame(term = rownames(fit$beta), beta = f17(ct$beta), se = f17(ct$SE),
                 df = f17(ct$df_Satt), p = f17(ct$p_Satt))
fitstats <- data.frame(tau2 = f17(fit$tau2), se_tau2 = f17(fit$se.tau2), I2 = f17(fit$I2),
                       H2 = f17(fit$H2), QE = f17(fit$QE), QEp = f17(fit$QEp),
                       QM = f17(fit$QM), QMp = f17(fit$QMp), k = fit$k,
                       version = as.character(packageVersion("metafor")))
write.csv(coefs, paste0(args[2], "_coefficients.csv"), row.names = FALSE, quote = FALSE)
write.csv(cs, paste0(args[2], "_cr2.csv"), row.names = FALSE, quote = FALSE)
write.csv(fitstats, paste0(args[2], "_fit.csv"), row.names = FALSE, quote = FALSE)
