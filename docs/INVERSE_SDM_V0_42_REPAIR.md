# V0.42 execution repair

Initial run 49091105366 stopped at the unit test before the real data step: DataFrame.mode is a pandas method, not the column named mode. Replace attribute access with explicit brackets throughout module, runner and tests. Explicitly convert the eligible rate arrays to float for exact replay checks even when there are zero supported events. Add an all-missing weather regression test. No source, archive hash, date convention, coverage gate, candidate, or estimand changed. Original failure preserved; no new ecological conclusion before successful replay.
