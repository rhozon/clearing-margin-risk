# Model change policy

1. Every change is a pull request with a description of what changes, why, and its effect on
   margin (portfolio by portfolio) and on the back-test.
2. Changes are classed as **minor** (code with no effect on results, data fixes), **material**
   (parameters, calibration window, MPOR, confidence level) or **model** (method).
3. Minor changes need one reviewer. Material changes need the head of risk methodology and are
   reported to the Risk Committee. Model changes need the Risk Committee's approval, an updated
   whitepaper and, for tier 1 models, an independent validation before going live, and the
   regulator's notice where the rulebook requires it.
4. CI runs the test suite and recomputes the figures in the whitepaper on a sample on every
   pull request; a change that moves a published figure has to say so in its description.
5. Each release is tagged; the tag, the data snapshot and the parameters are recorded with
   every margin run, so any past margin can be reproduced.
