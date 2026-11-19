# clubSandwich check for analysis/cr2.py: CR2 with Satterthwaite (Bell-McCaffrey) df.
# Usage: Rscript cr2_check.R data.csv y cluster weight out.csv term1 term2 ...
# weight is "" for no weights. Writes case, term, beta, se, df, p.
#
# References (docs/references_checked.md):
#   Bell, R. M., & McCaffrey, D. F. (2002). Bias reduction in standard errors for linear
#     regression with multi-stage samples. Survey Methodology, 28(2), 169–181.
#   Pustejovsky, J. E., & Tipton, E. (2018). Small-sample methods for cluster-robust variance
#     estimation and hypothesis testing in fixed effects models. Journal of Business & Economic
#     Statistics, 36(4), 672–683. https://doi.org/10.1080/07350015.2016.1247004
args <- commandArgs(trailingOnly = TRUE)
suppressMessages(library(clubSandwich))
d <- read.csv(args[1])
f <- reformulate(args[6:length(args)], response = args[2])
cl <- d[[args[3]]]

run <- function(fit, case, inverse_var) {
  ct <- coef_test(fit, vcov = "CR2", cluster = cl, test = "Satterthwaite",
                  inverse_var = inverse_var)
  data.frame(case = case, term = names(coef(fit)), beta = ct$beta, se = ct$SE,
             df = ct$df_Satt, p = ct$p_Satt)
}

out <- run(lm(f, data = d), "unweighted", FALSE)
if (nchar(args[4]) > 0) {
  d$.w <- d[[args[4]]]
  fit_w <- lm(f, data = d, weights = .w)
  out <- rbind(out, run(fit_w, "weighted_identity", FALSE),
               run(fit_w, "weighted_inverse_var", TRUE))
}
num <- sapply(out, is.numeric)
out[num] <- lapply(out[num], function(v) sprintf("%.17g", v))
write.csv(out, args[5], row.names = FALSE, quote = FALSE)
