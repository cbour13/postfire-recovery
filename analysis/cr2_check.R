# clubSandwich check for analysis/cr2.py: CR2 with Satterthwaite (Bell-McCaffrey) df.
# Usage: Rscript cr2_check.R data.csv y cluster weight out.csv term1 term2 ...
# weight is "" for no weights. Writes case, term, beta, se, df, p.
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
