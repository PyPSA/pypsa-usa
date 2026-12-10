# shellcheck shell=bash
# Environment prelude for running PyPSA-USA on a cluster. `source` it at the top
# of every job script and interactive shell (a tjob session, an salloc
# allocation) that runs this repository's code:
#
#   source workflow/slurm_env.sh                     # from the repository root
#   source "$PYPSAUSA_REPO/workflow/slurm_env.sh"
#
# It sources the site profile (modules, cache root, TLS bundle, solver licence,
# default partition, submit ceiling), then does the parts every site shares:
# finds the repository, puts the uv environment's bin/ and workflow/bin on
# PATH, moves caches under the profile's cache root and selects the Agg
# matplotlib backend. Without a profile it still does the shared parts, which
# is all a cluster without modules needs. See docs/source/about-slurm.md.
#
# Knobs, all optional. The prefix is PYPSAUSA_, not PYPSA_: pypsa reads every
# PYPSA_* environment variable as a library option.
#   PYPSAUSA_SITE_ENV    site profile; default workflow/config/site_env.sh.
#                        `none` skips it silently. Example to copy:
#                        workflow/repo_data/site/site_env.sherlock.sh
#   PYPSAUSA_VENV        uv project environment; default <repo>/.venv. Give each
#                        worktree its own, outside the checkout.
#   PYPSAUSA_CACHE_ROOT  root for the uv / pip / XDG / matplotlib caches; unset
#                        leaves them where the tools put them.
#   PYPSAUSA_REPO        repository root, used only when this file is sourced
#                        by a shell that cannot report its path (not bash).
#
# Safe to source twice and under `set -euo pipefail`: nothing here aborts the
# caller; problems are reported on stderr.

# Repository root: the checkout this file belongs to. Preferred over an
# exported PYPSAUSA_REPO so that sourcing another worktree's copy switches to
# that worktree. A job script finds this file through $SLURM_SUBMIT_DIR or
# PYPSAUSA_REPO, because sbatch runs a spooled copy of the script itself.
if [ -n "${BASH_SOURCE[0]:-}" ] && [ -f "${BASH_SOURCE[0]}" ]; then
    PYPSAUSA_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
elif [ -z "${PYPSAUSA_REPO:-}" ]; then
    PYPSAUSA_REPO="$PWD"
    while [ "$PYPSAUSA_REPO" != / ] && [ ! -f "$PYPSAUSA_REPO/workflow/Snakefile" ]; do
        PYPSAUSA_REPO="$(dirname "$PYPSAUSA_REPO")"
    done
fi
export PYPSAUSA_REPO
if [ ! -f "$PYPSAUSA_REPO/workflow/Snakefile" ]; then
    echo "slurm_env.sh: $PYPSAUSA_REPO is not a PyPSA-USA checkout; set PYPSAUSA_REPO" >&2
fi

# Site profile.
_pypsausa_site="${PYPSAUSA_SITE_ENV:-$PYPSAUSA_REPO/workflow/config/site_env.sh}"
if [ "$_pypsausa_site" = none ]; then
    :
elif [ -f "$_pypsausa_site" ]; then
    # shellcheck source=/dev/null
    . "$_pypsausa_site"
else
    echo "slurm_env.sh: no site profile at $_pypsausa_site; continuing without one." >&2
    echo "  To create one: cp workflow/repo_data/site/site_env.sherlock.sh workflow/config/site_env.sh" >&2
    echo "  and edit it (or set PYPSAUSA_SITE_ENV=none to silence this)." >&2
fi

# Modules, in the profile's order. Lmod's shell functions are not written for
# `set -u`, so it is lifted for the loads and restored afterwards.
if [ -n "${PYPSAUSA_MODULES[*]:-}" ]; then
    if command -v module > /dev/null 2>&1; then
        case $- in *u*) _pypsausa_nounset=1; set +u ;; *) _pypsausa_nounset=0 ;; esac
        for _pypsausa_mod in "${PYPSAUSA_MODULES[@]}"; do
            # shellcheck disable=SC2086  # "devel uv/0.10.8" is two words on purpose
            if ! module load $_pypsausa_mod > /dev/null 2>&1; then
                echo "slurm_env.sh: 'module load $_pypsausa_mod' failed; skipped (check: module spider)" >&2
            fi
        done
        if [ "$_pypsausa_nounset" = 1 ]; then set -u; fi
    else
        echo "slurm_env.sh: the site profile lists modules but this shell has no 'module' command; skipped" >&2
    fi
fi

# Caches off $HOME.
if [ -n "${PYPSAUSA_CACHE_ROOT:-}" ]; then
    export UV_CACHE_DIR="${UV_CACHE_DIR:-$PYPSAUSA_CACHE_ROOT/uv}"
    export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$PYPSAUSA_CACHE_ROOT/pip}"
    export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$PYPSAUSA_CACHE_ROOT/xdg}"
    export MPLCONFIGDIR="${MPLCONFIGDIR:-$PYPSAUSA_CACHE_ROOT/matplotlib}"
    if ! mkdir -p "$UV_CACHE_DIR" "$PIP_CACHE_DIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" 2> /dev/null; then
        echo "slurm_env.sh: cannot create caches under $PYPSAUSA_CACHE_ROOT" >&2
    fi
fi
export MPLBACKEND="${MPLBACKEND:-Agg}"

# TLS: requests uses its own bundle unless told otherwise; follow the profile's.
if [ -n "${SSL_CERT_FILE:-}" ]; then
    export REQUESTS_CA_BUNDLE="${REQUESTS_CA_BUNDLE:-$SSL_CERT_FILE}"
fi

# The uv environment. `uv sync --frozen --extra dev` creates it (on a compute
# node). Its bin/ goes first on PATH because tests and scripts spawn the bare
# `snakemake`, `python` and `ruff` executables.
export UV_PROJECT_ENVIRONMENT="${PYPSAUSA_VENV:-$PYPSAUSA_REPO/.venv}"
if [ ! -x "$UV_PROJECT_ENVIRONMENT/bin/python" ]; then
    echo "slurm_env.sh: no environment at $UV_PROJECT_ENVIRONMENT yet; create it with" \
        "'uv sync --frozen --extra dev' on a compute node, or set PYPSAUSA_VENV" >&2
fi
# Moved to the front if already present, so a module loaded above cannot
# shadow the environment's python, and a second source adds nothing. The
# directory is quoted so it is matched literally, not as a glob, and the
# removal repeats because one pass leaves the second of two adjacent copies.
for _pypsausa_dir in "$PYPSAUSA_REPO/workflow/bin" "$UV_PROJECT_ENVIRONMENT/bin"; do
    _pypsausa_path=":$PATH:"
    while [ "$_pypsausa_path" != "${_pypsausa_path//:"$_pypsausa_dir":/:}" ]; do
        _pypsausa_path="${_pypsausa_path//:"$_pypsausa_dir":/:}"
    done
    _pypsausa_path="${_pypsausa_path#:}"
    _pypsausa_path="${_pypsausa_path%:}"
    export PATH="$_pypsausa_dir${_pypsausa_path:+:$_pypsausa_path}"
done

unset _pypsausa_site _pypsausa_mod _pypsausa_nounset _pypsausa_dir _pypsausa_path
true
