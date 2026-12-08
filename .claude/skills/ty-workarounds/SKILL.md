---
name: ty-workarounds
description: >-
  Workaround for the upstream `ty` bug where Altair loses the chart type after a `mark_*()`
  call (`missing-attribute: ... has no attribute 'encode'`). Load when `ty check` flags
  Altair code, or before adding any `# ty: ignore`.
---

# `ty` workarounds for known upstream bugs

## Altair: `ty` loses the chart type after a `mark_*()` call

Altair decorates every `mark_*` method with `@use_signature`, whose return type is expressed through
a hand-written generic `TypeAliasType` over `Concatenate`. Since ty 0.0.64, ty resolves that alias
but never solves its type variable, so `alt.Chart(df).mark_line()` infers as the bare
`R@__call__` (`T@__call__` before ty 1.0) and the next call in the chain fails with
`missing-attribute: Object of type 'R@__call__' has no attribute 'encode'`. The code is correct —
pyright infers `Chart` — and this is upstream ty bug
[astral-sh/ty#2520](https://github.com/astral-sh/ty/issues/2520). Still present on ty 1.3.0 with
Altair 6.4.0 (checked on 2026-12-08, on `alt.Chart(df).mark_line().encode(...)`).

**How to apply:** put `# ty: ignore[missing-attribute]` on the line that `ty` reports, which is
usually the `.encode(` line of each chart chain. Later calls on the unsolved type can also be
reported (`.properties`, for example) as `missing-attribute` or `missing-union-attribute`, and a
chart returned from a function typed `-> alt.Chart` as `invalid-explicit-return`. Name only the rule
that `ty` printed. Restructuring does not help: annotating an intermediate variable as `alt.Chart`
instead raises `invalid-assignment`, and calling `.encode()` before `.mark_*()` just moves the
unsolved type variable to the function's return.

**How to tell that ty has fixed the bug:** `unused-ignore-comment` is off in `pyproject.toml`, so
a fixed bug shows no warning by default. Run `uv run ty check --warn unused-ignore-comment` on a
branch after upgrading `ty`. When every Altair suppression is reported as unused, delete them all.

**Rule names changed in ty 1.0 to 1.3.** Old names in an ignore comment still work but print a
`renamed-rule-in-ignore-comment` warning. The renames are `unresolved-import` → `import-not-found`,
`unresolved-attribute` → `missing-attribute`, `invalid-return-type` → `invalid-explicit-return`,
`call-non-callable` → `not-callable`, `invalid-method-override` → `incompatible-method-override`,
`invalid-mutable-override` → `incompatible-mutable-override`, and `invalid-key` →
`invalid-typed-dict-key`. `uv run ty check --add-ignore` writes the new names.
