# R check for analysis/hazard.py: weighted cloglog GLM with CR1 cluster variance.
# Usage: Rscript cloglog_check.R data.csv out_beta.csv out_vcov.csv term1 term2 ...
# data.csv has y, w (weights), cl (cluster) and the terms. vcovCL with HC1 and
# the cluster adjustment: G/(G-1) x (N-1)/(N-K).
args <- commandArgs(trailingOnly = TRUE)
suppressMessages(library(sandwich))
d <- read.csv(args[1])
f <- reformulate(args[4:length(args)], response = "y")
# Non-integer weights make binomial() warn about non-integer successes; the
# estimates are the weighted maximum likelihood ones regardless.
fit <- suppressWarnings(glm(f, data = d, weights = w, family = binomial(link = "cloglog"),
                            control = glm.control(epsilon = 1e-14, maxit = 100)))
V <- vcovCL(fit, cluster = d$cl, type = "HC1", cadjust = TRUE)
write.csv(data.frame(term = names(coef(fit)), beta = sprintf("%.17g", coef(fit))),
          args[2], row.names = FALSE, quote = FALSE)
write.csv(format(V, digits = 17), args[3], row.names = FALSE, quote = FALSE)
