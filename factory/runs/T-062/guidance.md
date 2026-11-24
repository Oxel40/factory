## Guidance received 2026-11-24

### T-062: Fix the evaluator nits of recent tasks

asked: 2026-11-24T06:14:18Z
reason: no approval after 5 rounds

Run journal: `factory/runs/T-062/20261124T044802Z` (on main once the retro lands). Branch: `factory/T-062-20261124T044802Z`.

#### Question

> VERDICT: REVISE
> 
> The implementer ran twice in round 5, and neither run changed a product file or wrote a report. Nothing was measured or evaluated.
> 
> Still to address, from round 4:
> 
> > VERDICT: REVISE
> > 
> > The implementer ran twice in round 4, and neither run changed a product file or wrote a report. Nothing was measured or evaluated.
> > 
> > Still to address, from round 3:
> > 
> > > VERDICT: REVISE
> > > 
> > > The implementer ran twice in round 3, and neither run changed a product file or wrote a report. Nothing was measured or evaluated.
> > > 
> > > Still to address, from round 2:
> > > 
> > > > VERDICT: REVISE
> > > > 
> > > > The implementer ran twice in round 2, and neither run changed a product file or wrote a report. Nothing was measured or evaluated.
> > > > 
> > > > Still to address, from round 1:
> > > > 
> > > > > VERDICT: REVISE
> > > > > 
> > > > > The implementer ran twice in round 1, and neither run changed a product file or wrote a report. Nothing was measured or evaluated.

#### Answer

Not a problem with this task. From 06:03Z to about 07:09Z on 2026-11-24, Strata's engine was stuck
in a non-finite (NaN) state (#879), and every agent request failed whatever its prompt. Strata is
healthy again after a fresh model load. Retry the task unchanged. Ignore this attempt's journal and
take nothing from it into the plan.

