# FABM invariant research

Independent research repository; not an upstream fork or a proposed fix.

## Shared-engine screening

Pinned revisions: FABM `2926fb6a2b3471036d893f78ea8e76cb1f278619`; ERSEM `553dca844e037db252de88e97f2188ba92e92c4e`.

One GitHub Actions matrix screens additive interior and boundary sources, instance-order invariance, repeated-call stability, and conserved inventory response. Cases include an analytic tracer control, GOTM NPZD, GOTM Fasham, component NPZD, and ERSEM 26.02 (DVM removed for the scalar/horizontal PyFABM host as in the upstream Python example). The 1D Python library represents independent horizontal cells, not a vertical ocean column. Results are screening evidence, not an SS defect classification; any discrepancy needs native-host reachability, independent oracle, materiality, and duplication checks before proposing an upstream change.

No upstream source modification or submission is made.
