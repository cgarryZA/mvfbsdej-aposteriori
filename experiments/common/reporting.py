"""Console and acceptance reporting shared by the studies."""


def format_value(x, spec):
    """x formatted with the format spec, or ``n/a`` for None."""
    return "n/a" if x is None else format(x, spec)


def format_corr(x):
    """A correlation to three decimals, or ``n/a`` for None."""
    return format_value(x, ".3f")


def require_conditions(what, conditions):
    """Check the acceptance conditions of the study labelled what, a caller-supplied description. Each condition is a
    tuple (name, observed, requirement, holds). Every condition with holds false is printed as ``FAILED what: name =
    observed, required requirement``, and a RuntimeError then gives the same observed values and requirements. A
    study calls this before it writes its result, so a failed run publishes nothing."""
    failed = [f"{name} = {observed}, required {requirement}"
              for name, observed, requirement, holds in conditions if not holds]
    if failed:
        for line in failed:
            print(f"FAILED {what}: {line}", flush=True)
        raise RuntimeError(f"{what} failed and wrote no result: " + "; ".join(failed))
