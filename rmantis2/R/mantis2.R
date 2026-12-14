#' Set up a Python environment for Mantis 2
#'
#' Creates (or reuses) a Python virtual environment and installs the
#' Mantis package with its v2 extras (Chronos-2 + PyTorch). On Intel Macs,
#' where PyTorch 2.2.2 is the newest build, it also pins compatible NumPy
#' and transformers versions; other platforms get current versions.
#'
#' @param envname Name of the virtualenv (default "mantis2-r").
#' @param ref Git tag/branch of the Mantis repo to install (default "mantis-v2.0.0").
#' @param python_version Python version to use if one must be installed.
#' @export
mantis2_setup <- function(envname = "mantis2-r", ref = "mantis-v2.0.0", python_version = "3.11") {
  if (!reticulate::virtualenv_exists(envname)) {
    python <- tryCatch(
      reticulate::virtualenv_starter(python_version),
      error = function(e) NULL
    )
    if (is.null(python)) {
      message("No suitable Python found; installing Python ", python_version, "...")
      python <- reticulate::install_python(version = python_version)
    }
    reticulate::virtualenv_create(envname, python = python)
  }
  
  pkg <- sprintf("mantis[v2] @ git+https://github.com/carsondudley1/Mantis.git@%s", ref)
  
  pins <- .mantis2_platform_pins()
  reticulate::virtualenv_install(envname, c(pkg, pins), ignore_installed = FALSE)
  if (length(pins)) {
    message("Intel Mac detected: PyTorch 2.2.2 is the newest available, so ",
            "compatible versions were installed (", paste(pins, collapse = ", "), ").")
  }
  message("Mantis 2 installed in virtualenv '", envname, "'.")
  invisible(envname)
}

# PyTorch stopped publishing Intel macOS builds after 2.2.2. Newer NumPy (2.x)
# and transformers (which require torch >= 2.6) don't work with it, so pin
# them on Intel Macs only. Every other platform gets current versions.
.mantis2_platform_pins <- function() {
  info <- Sys.info()
  is_intel_mac <- identical(unname(info[["sysname"]]), "Darwin") &&
    unname(info[["machine"]]) %in% c("x86_64", "i386")
  if (!is_intel_mac) return(character())
  c("torch==2.2.2", "numpy<2", "pandas<2.3", "transformers>=4.41,<4.50")
}

#' Download Mantis 2 checkpoint files
#'
#' Downloads `config.json` and `model.safetensors` from the GitHub release.
#'
#' @param dest_dir Directory to save into (default "models/mantis2").
#' @param version Release tag (default "mantis-v2.0.0").
#' @param overwrite Re-download files that already exist.
#' @export
mantis2_download_weights <- function(dest_dir = "models/mantis2", version = "mantis-v2.0.0", overwrite = FALSE){
  dir.create(dest_dir, recursive = TRUE, showWarnings = FALSE)
  
  base <- sprintf("https://github.com/carsondudley1/Mantis/releases/download/%s", version)
  old_timeout <- getOption("timeout")
  on.exit(options(timeout = old_timeout))
  
  options(timeout = max(3600, old_timeout))
  for (f in c("config.json", "model.safetensors")) {
    dest <- file.path(dest_dir, f)
    if (file.exists(dest) && !overwrite) next
    message("Downloading ", f, "...")
    utils::download.file(paste0(base, "/", f), dest, mode = "wb")
  }
  invisible(dest_dir)
}

.mantis2_cache <- new.env(parent = emptyenv())

# Load a Mantis 2 model
#
# Loads the checkpoint once and caches it, so repeated forecasts are fast.
#
#' @param checkpoint_dir Folder with `config.json` and `model.safetensors`.
#' @param device "cpu", "cuda", or "mps".
#' @param envname Virtualenv created by [mantis2_setup()].
#' @return A Python `Mantis2` object (pass to [mantis2_forecast()]).
#' @export
mantis2_load <- function(checkpoint_dir = "models/mantis2", device = "cpu",envname = "mantis2-r") {
  checkpoint_dir <- normalizePath(checkpoint_dir, mustWork = TRUE)  # expands the directory for python
  key <- paste(checkpoint_dir, device, sep = "|")
  if (!is.null(.mantis2_cache[[key]])) return(.mantis2_cache[[key]])
  # USEE the mantis2 virtualenv unless Python is already initialized or the ser has pointed RETICULATE_PYTHON somewhere else.
  if (!is.null(envname) && !reticulate::py_available() &&
      !nzchar(Sys.getenv("RETICULATE_PYTHON"))) {
    reticulate::use_virtualenv(envname, required = TRUE)
  }
  v2 <- reticulate::import("mantis.v2", convert = FALSE)
  model <- v2$Mantis2(checkpoint_dir = checkpoint_dir, device = device)
  .mantis2_cache[[key]] <- model
  model
}

# Forecast with Mantis 2
#
# Produces 16-week-ahead probabilistic forecasts (21 quantiles) for 1 to 6 aligned weekly series.
#
#' @param time_series A numeric vector (one series), or a matrix / data frame
#'   / list of equal-length numeric vectors (up to 6 series, forecast jointly).
#'   Ordered oldest to newest, at least 8 weeks; `NA` = missing.
#'   If a matrix, series are columns (weeks in rows).
#' @param start_date Optional date of the first observation. Mantis 2 assumes the first week supplied is ISO week 1 (early January); giving the real
#' date shifts the model's seasonal features to the true calendar.  Only the week of year matters.
#' @param model A model from [mantis2_load()]. Loaded with defaults if NULL.
#' @param tidy If TRUE (default), return a long data frame; otherwise a numeric array of dimension (series, quantile, horizon).
#' @param ... Passed to [mantis2_load()] when `model` is NULL.
#' @return Data frame with columns `series`, `horizon`, `quantile`, `value`, or a 3-D array.
#' @export
mantis2_forecast <- function(time_series, start_date = NULL, model = NULL,
                             tidy = TRUE, ...) {
  if (is.null(model)) model <- mantis2_load(...)

  if (is.data.frame(time_series)) time_series <- as.list(time_series)
  if (is.matrix(time_series)) {
    nms <- colnames(time_series)
    time_series <- lapply(seq_len(ncol(time_series)), function(j) time_series[, j])
    names(time_series) <- nms
  }
  if (is.numeric(time_series)) time_series <- list(time_series)

  #Some funcitons for series lengths, count, and lockback time
  lens <- vapply(time_series, length, integer(1))
  if (length(unique(lens)) != 1) stop("All series must have the same length.")
  if (length(time_series) > 6) stop("Mantis 2 accepts at most 6 series.")
  if (lens[1] < 8) stop("Need at least 8 weeks of history.")

  series_names <- names(time_series)
  if (is.null(series_names) || any(series_names == "")) {
    series_names <- paste0("series_", seq_along(time_series))
  }

  mat <- do.call(rbind, lapply(time_series, as.numeric))
  mat[is.na(mat)] <- NaN

  np <- reticulate::import("numpy", convert = FALSE)
  arr <- np$asarray(mat, dtype = "float32")
  if (is.null(start_date)) {
    out <- reticulate::py_to_r(model$predict(arr))
  } else {
    # Model normally treats week 1 of the input as ISO week 1 (early Jan);
    # shift its seasonal features to the real week of year instead.
    iso_week <- min(as.integer(format(as.Date(start_date), "%V")), 52L)
    helpers <- reticulate::import_from_path(
      "rmantis_v2", system.file("python", package = "rmantis2"), convert = FALSE
    )
    out <- reticulate::py_to_r(helpers$predict_with_start(model, arr, iso_week))
  }
  quantiles <- unlist(reticulate::py_to_r(model$quantiles))
  out <- array(out, dim = dim(out))
  dimnames(out) <- list(series_names, as.character(quantiles), NULL)

  if (!tidy) return(out)

  grid <- expand.grid(
    series = series_names,
    quantile = quantiles,
    horizon = seq_len(dim(out)[3]),
    stringsAsFactors = FALSE
  )
  grid$value <- as.vector(out)
  grid <- grid[order(match(grid$series, series_names), grid$horizon, grid$quantile),
               c("series", "horizon", "quantile", "value")]
  rownames(grid) <- NULL
  grid
}
