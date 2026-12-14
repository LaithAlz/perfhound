-- Server starts become runs of their own (D61): workload 'startup', with metrics such as
-- ready_s and compile_s in run_metrics and no rows in inference_requests. The list of
-- allowed workloads is a guard against typos, so widening it is a deliberate change.
ALTER TABLE runs DROP CONSTRAINT runs_workload_check;
ALTER TABLE runs ADD CONSTRAINT runs_workload_check CHECK (workload IN ('inference', 'game', 'startup'));
