"""Documented one-time conversion entrypoint for maintainers.

The MVP runtime does not depend on R or `.RData` files. `GRN_params_100` is
checked in as `scmultisim/data/GRN_params_100.csv`. If maintainers need to
refresh it from upstream R data, do that outside the package runtime and write
the same CSV schema: `target,regulator,effect`.

"""

from __future__ import annotations


def main() -> None:
    raise SystemExit(
        "No runtime conversion is performed. Refresh scmultisim/data/GRN_params_100.csv "
        "offline if upstream data changes.",
    )


if __name__ == "__main__":
    main()
