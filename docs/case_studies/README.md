# Case studies

Three studies of how INVSTID's components were validated and how they are
meant to be used. Each separates **established findings**, measured during
the original research on market data that cannot be redistributed, from
**illustrative results**, generated on synthetic data by a script in
[`examples/case_studies/`](../../examples/case_studies/) that anyone can rerun.
Established findings are reported, not reproduced. Illustrative results show
the method and are not evidence about any market.

| Study | Question | Script |
| --- | --- | --- |
| [Indicator validation and platform parity](indicator_validation.md) | Does each indicator compute its definition, and does it agree with the platform it was first written for? | `indicator_validation.py` |
| [Statistical profiling of an indicator](indicator_profiling.md) | What does an indicator do on its own, and what can honestly be said about what follows it? | `indicator_profiling.py` |
| [Simulation engine design and validation](simulation_validation.md) | Does the engine do what its execution contract says? | `simulation_validation.py` |

None of the studies contains trading strategies, strategy settings or
performance results. For how the components fit together in one study, see
[`examples/13_research_workflow.py`](../../examples/13_research_workflow.py).
