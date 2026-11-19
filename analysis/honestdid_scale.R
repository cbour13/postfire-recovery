# Rambachan-Roth relative-magnitudes bounds with the scale taken from a chosen
# set of pre-fire changes (docs/followup_checks_spec.md, row e; exploratory,
# added after the results were seen, at Christian's request).
#
# The registered bounds (analysis/honestdid.R) let each post-fire change in
# the trend violation be at most Mbar times the largest of all pre-fire
# changes. HonestDiD 0.2.8 builds that set as a union over which pre-fire
# change is the largest, one set per change s and sign, each made by
# .computeConditionalCS_DeltaRM_fixedS (read from the installed source of
# computeConditionalCS_DeltaRM). With post-period moments only, the
# registered setting, each set is tested on the constraints of the post-fire
# changes alone, each bounded by Mbar times change s. So the union over a
# subset of s takes the scale from that subset. Here the union runs over:
#   outside   s = -4, -3: the changes -6 to -5 and -5 to -4, both summers
#             outside the three-summer window (-3 to -1)
#   touching  s = -4, -3, -2: also the change -4 to -3, which ends in it
#   all       every s: must equal createSensitivityResults_relativeMagnitudes
#             (checked here, interval by interval)
# Every other setting is the registered call's: C-LF (hybrid "LF", kappa =
# alpha / 10), alpha 0.05, 1,000 grid points, seed 0, and the grid of
# analysis/honestdid.R (centred on the estimate, widened while the interval
# touches an edge), sized with this scale. Breakdown: the largest Mbar whose
# interval excludes 0, by bisection to 0.01, as registered.
#
# Usage: Rscript analysis/honestdid_scale.R <cases.json> <outside|touching|all>
#        <bounds.csv> <breakdown.csv> [nobreakdown]
#
# References (docs/references_checked.md):
#   Rambachan, A., & Roth, J. (2023). A more credible approach to parallel trends. The Review of
#     Economic Studies, 90(5), 2555–2591. https://doi.org/10.1093/restud/rdad018

suppressMessages({
  library(HonestDiD)
  library(jsonlite)
  library(parallel)
})

GRID_POINTS <- 1000
MBAR <- c(0.5, 1, 1.5, 2)
TOLERANCE <- 0.01
MBAR_CAP <- 1024
ALPHA <- 0.05

allowed_s <- function(num_pre, rule) {
  all_s <- -(num_pre - 1):0
  switch(rule,
         outside = all_s[1:2],
         touching = all_s[1:3],
         all = all_s,
         stop("rule must be outside, touching or all"))
}

unpack <- function(case, s_set) {
  b <- unlist(case$betahat)
  sigma <- do.call(rbind, lapply(case$sigma, unlist))
  pre <- seq_len(case$num_pre)
  post <- case$num_pre + seq_len(case$num_post)
  l <- basisVector(index = case$target, size = case$num_post)
  changes <- diff(c(b[pre], 0))                 # change k <-> s = k - num_pre
  list(b = b, sigma = sigma, l = l, s_set = s_set,
       theta = sum(l * b[post]),
       sd_theta = sqrt(drop(t(l) %*% sigma[post, post] %*% l)),
       scale = max(abs(changes[case$num_pre + s_set])),
       scale_all = max(abs(changes)))
}

quietly <- function(expr, counter) {
  withCallingHandlers(expr, warning = function(w) {
    counter$n <- counter$n + 1
    invokeRestart("muffleWarning")
  })
}

union_set <- function(case, u, mbar, lo, hi) {
  accept <- rep(0, GRID_POINTS)
  for (s in u$s_set) {
    for (positive in c(TRUE, FALSE)) {
      r <- HonestDiD:::.computeConditionalCS_DeltaRM_fixedS(
        s = s, max_positive = positive, Mbar = mbar, betahat = u$b, sigma = u$sigma,
        numPrePeriods = case$num_pre, numPostPeriods = case$num_post, l_vec = u$l,
        alpha = ALPHA, hybrid_flag = "LF", hybrid_kappa = ALPHA / 10,
        postPeriodMomentsOnly = TRUE, gridPoints = GRID_POINTS, grid.ub = hi, grid.lb = lo, seed = 0)
      accept <- pmax(accept, r$accept)
    }
  }
  grid <- seq(lo, hi, length.out = GRID_POINTS)
  list(lb = suppressWarnings(min(grid[accept == 1])), ub = suppressWarnings(max(grid[accept == 1])))
}

rm_interval <- function(case, u, mbar, counter) {
  half <- 4 * u$sd_theta + 1.5 * case$target * mbar * u$scale + 1e-6
  for (attempt in 1:8) {
    lo <- u$theta - half
    step <- 2 * half / (GRID_POINTS - 1)
    if (lo < 0 && lo + 2 * half > 0) lo <- -round(-lo / step) * step   # 0 on the grid
    hi <- lo + (GRID_POINTS - 1) * step
    r <- quietly(union_set(case, u, mbar, lo, hi), counter)
    touches <- r$lb <= lo + step / 2 || r$ub >= hi - step / 2
    if (is.finite(r$lb) && !touches) {
      return(data.frame(lb = r$lb, ub = r$ub, widened = attempt - 1, grid_lb = lo, grid_ub = hi))
    }
    half <- 2 * half
  }
  data.frame(lb = NA_real_, ub = NA_real_, widened = 8, grid_lb = NA_real_, grid_ub = NA_real_)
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

check_against_package <- function(case, u, mbar, ci, counter) {
  # With every change allowed, the union must be HonestDiD's own set.
  r <- quietly(createSensitivityResults_relativeMagnitudes(
    u$b, u$sigma, case$num_pre, case$num_post, Mbarvec = mbar, l_vec = u$l,
    gridPoints = GRID_POINTS, grid.lb = ci$grid_lb, grid.ub = ci$grid_ub), counter)
  if (!isTRUE(all.equal(c(r$lb, r$ub), c(ci$lb, ci$ub), tolerance = 0))) {
    stop(sprintf("the union over every change differs from HonestDiD's set: %g %g against %g %g",
                 ci$lb, ci$ub, r$lb, r$ub))
  }
}

run_case <- function(i, cases, rule, with_breakdown) {
  case <- cases[[i]]
  u <- unpack(case, allowed_s(case$num_pre, rule))
  counter <- new.env(); counter$n <- 0
  id <- data.frame(case = i, group = case$group, panel_group = case$panel_group, year = case$year,
                   rule = rule, allowed_s = paste(u$s_set, collapse = " "), scale = u$scale,
                   registered_scale = u$scale_all)
  rows <- list()
  for (m in MBAR) {
    ci <- rm_interval(case, u, m, counter)
    if (rule == "all" && is.finite(ci$lb)) check_against_package(case, u, m, ci, counter)
    rows[[length(rows) + 1]] <- cbind(id, M = m, ci[, c("lb", "ub", "widened")], estimate = u$theta)
  }
  bd <- if (with_breakdown) breakdown(case, u, counter) else c(breakdown = NA, capped = NA, calls = 0)
  list(bounds = do.call(rbind, rows),
       breakdown = cbind(id, estimate = u$theta, breakdown_mbar = bd[["breakdown"]], capped = bd[["capped"]],
                         rm_calls = bd[["calls"]], solver_warnings = counter$n))
}

main <- function(args) {
  cases <- fromJSON(args[1], simplifyVector = FALSE)
  rule <- args[2]
  with_breakdown <- !(length(args) >= 5 && args[5] == "nobreakdown")
  cores <- max(1, detectCores() - 1)
  out <- mclapply(seq_along(cases), run_case, cases = cases, rule = rule,
                  with_breakdown = with_breakdown, mc.cores = cores)
  failed <- vapply(out, inherits, logical(1), what = "try-error")
  if (any(failed)) stop(paste("cases failed:", paste(which(failed), collapse = ", "), out[failed][[1]]))
  write.csv(do.call(rbind, lapply(out, `[[`, "bounds")), args[3], row.names = FALSE)
  write.csv(do.call(rbind, lapply(out, `[[`, "breakdown")), args[4], row.names = FALSE)
  cat("HonestDiD:", as.character(packageVersion("HonestDiD")), "rule:", rule, "cases:", length(cases),
      "cores:", cores, "\n")
}

args <- commandArgs(trailingOnly = TRUE)
if (length(args) >= 4) main(args)
