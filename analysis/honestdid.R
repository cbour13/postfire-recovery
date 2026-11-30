# Rambachan-Roth sensitivity bounds for the first-round event study (HonestDiD).
#
# Each case is one group and target year: event-study coefficients relative to
# year -1 (pre-fire years -6 to -2, then the post-fire years) and their
# bootstrap covariance, from analysis/pretrend.py. For each case:
#   original            the usual 95% interval for the target year
#   relative_magnitudes Mbar = 0.5, 1, 1.5, 2: each post-fire year's change in
#                       the trend violation is at most Mbar times the largest
#                       pre-fire change
#   smoothness          M from the case's grid: the slope of the violation may
#                       change by at most M per year
#   breakdown           the largest Mbar at which the interval still excludes 0
#                       (bisection to 0.01)
#
# The relative-magnitudes interval comes from test inversion over a grid of
# candidate values. HonestDiD's default grid is +-20 SD around 0, which can cut
# off an interval around a large effect, so the grid here is centred on the
# estimate, wide enough for the Mbar bound, placed so that 0 is a grid point
# (when 0 is inside it), and doubled whenever the interval touches an edge.
#
# Usage: Rscript analysis/honestdid.R <cases.json> <bounds.csv> <breakdown.csv>
#
# References (docs/references_checked.md):
#   Rambachan, A., & Roth, J. (2023). A more credible approach to parallel trends. The Review of
#     Economic Studies, 90(5), 2555–2591. https://doi.org/10.1093/restud/rdad018

suppressMessages({
  library(HonestDiD)
  library(jsonlite)
  library(parallel)
})

args <- commandArgs(trailingOnly = TRUE)
cases <- fromJSON(args[1], simplifyVector = FALSE)
GRID_POINTS <- 1000
MBAR <- c(0.5, 1, 1.5, 2)
TOLERANCE <- 0.01
MBAR_CAP <- 1024

unpack <- function(case) {
  b <- unlist(case$betahat)
  sigma <- do.call(rbind, lapply(case$sigma, unlist))
  pre <- seq_len(case$num_pre)
  post <- case$num_pre + seq_len(case$num_post)
  l <- basisVector(index = case$target, size = case$num_post)
  list(b = b, sigma = sigma, l = l,
       theta = sum(l * b[post]),
       sd_theta = sqrt(drop(t(l) %*% sigma[post, post] %*% l)),
       max_pre_change = max(abs(diff(c(b[pre], 0)))))
}

# Count HonestDiD's solver warnings instead of printing them.
quietly <- function(expr, counter) {
  withCallingHandlers(expr, warning = function(w) {
    counter$n <- counter$n + 1
    invokeRestart("muffleWarning")
  })
}

rm_interval <- function(case, u, mbar, counter) {
  half <- 4 * u$sd_theta + 1.5 * case$target * mbar * u$max_pre_change + 1e-6
  for (attempt in 1:8) {
    lo <- u$theta - half
    step <- 2 * half / (GRID_POINTS - 1)
    if (lo < 0 && lo + 2 * half > 0) lo <- -round(-lo / step) * step   # 0 on the grid
    hi <- lo + (GRID_POINTS - 1) * step
    r <- quietly(createSensitivityResults_relativeMagnitudes(
      u$b, u$sigma, case$num_pre, case$num_post, Mbarvec = mbar, l_vec = u$l,
      gridPoints = GRID_POINTS, grid.lb = lo, grid.ub = hi), counter)
    touches <- r$lb <= lo + step / 2 || r$ub >= hi - step / 2
    if (is.finite(r$lb) && !touches) {
      return(data.frame(lb = r$lb, ub = r$ub, widened = attempt - 1))
    }
    half <- 2 * half
  }
  data.frame(lb = NA_real_, ub = NA_real_, widened = 8)
}

excludes_zero <- function(ci) !is.na(ci$lb) && (ci$lb > 0 || ci$ub < 0)

breakdown <- function(case, u, counter) {
  calls <- 0
  sig <- function(m) { calls <<- calls + 1; excludes_zero(rm_interval(case, u, m, counter)) }
  if (!sig(0)) return(c(breakdown = NA, capped = 0, calls = calls))
  lo <- 0; hi <- 1
  while (sig(hi)) {
    lo <- hi; hi <- 2 * hi
    if (hi > MBAR_CAP) return(c(breakdown = lo, capped = 1, calls = calls))
  }
  while (hi - lo > TOLERANCE) {
    mid <- (lo + hi) / 2
    if (sig(mid)) lo <- mid else hi <- mid
  }
  c(breakdown = lo, capped = 0, calls = calls)
}

run_case <- function(i) {
  case <- cases[[i]]
  u <- unpack(case)
  counter <- new.env(); counter$n <- 0
  id <- data.frame(case = i, group = case$group, panel_group = case$panel_group,
                   year = case$year)
  original <- constructOriginalCS(u$b, u$sigma, case$num_pre, case$num_post, l_vec = u$l)
  rows <- list(cbind(id, restriction = "original", M = NA, lb = original$lb,
                     ub = original$ub, widened = 0))
  for (m in MBAR) {
    rows[[length(rows) + 1]] <- cbind(id, restriction = "relative_magnitudes", M = m,
                                      rm_interval(case, u, m, counter))
  }
  sd <- quietly(createSensitivityResults(u$b, u$sigma, case$num_pre, case$num_post,
                                         Mvec = unlist(case$m_grid), l_vec = u$l), counter)
  rows[[length(rows) + 1]] <- cbind(id, restriction = "smoothness", M = sd$M,
                                    lb = sd$lb, ub = sd$ub, widened = 0)
  bd <- breakdown(case, u, counter)
  list(bounds = cbind(do.call(rbind, rows), estimate = u$theta),
       breakdown = cbind(id, estimate = u$theta, breakdown_mbar = bd[["breakdown"]],
                         capped = bd[["capped"]], rm_calls = bd[["calls"]],
                         max_pre_change = u$max_pre_change,
                         solver_warnings = counter$n))
}

cores <- max(1, detectCores() - 1)
out <- mclapply(seq_along(cases), run_case, mc.cores = cores)
failed <- vapply(out, inherits, logical(1), what = "try-error")
if (any(failed)) stop(paste("cases failed:", paste(which(failed), collapse = ", "),
                            out[failed][[1]]))
write.csv(do.call(rbind, lapply(out, `[[`, "bounds")), args[2], row.names = FALSE)
write.csv(do.call(rbind, lapply(out, `[[`, "breakdown")), args[3], row.names = FALSE)
cat("HonestDiD:", as.character(packageVersion("HonestDiD")), "cases:", length(cases),
    "cores:", cores, "\n")
