-- Live detections, written every minute by radiator_analysis/score_live.py
-- and read by the monitoring interface.
--
-- Run once in the Supabase SQL editor (Project -> SQL Editor -> New query).

create table if not exists public.detections (
    id                  bigint generated always as identity primary key,

    scored_at           timestamptz not null,   -- when the scorer ran
    window_time         timestamptz,            -- the reading that was judged
    radiator_id         text        not null,   -- e.g. apt1_living_room
    method              text        not null
                        check (method in ('threshold_rule', 'z_score', 'isolation_forest')),
    state               text        not null
                        check (state in ('normal', 'low', 'fault', 'not_running', 'offline')),

    score               double precision,       -- cooling (rule), z (z-score) or anomaly score (IF)
    threshold           double precision,       -- the value the score is compared against
    cooling_c           double precision,       -- 5-minute mean supply - return
    flagged_minutes     double precision,       -- how long the current run of flags has lasted
    model_baseline_end  text,                   -- which fitted model produced the row

    created_at          timestamptz not null default now()
);

create index if not exists detections_latest_idx
    on public.detections (radiator_id, method, scored_at desc);

-- The newest row per radiator and method: what the interface shows.
-- security_invoker makes the view obey the table's row level security.
create or replace view public.detection_status
with (security_invoker = true) as
select distinct on (radiator_id, method) *
from public.detections
order by radiator_id, method, scored_at desc;

-- Access ------------------------------------------------------------------
-- The interface reads with the publishable key (anon role): read only.
-- The scorer on the VM writes with the SECRET key, which bypasses row level
-- security, so no insert policy is needed and the publishable key cannot be
-- used to forge detections.
alter table public.detections enable row level security;

drop policy if exists "interface may read detections" on public.detections;
create policy "interface may read detections"
    on public.detections for select
    to anon
    using (true);

-- Optional housekeeping: keep two weeks of history.
-- delete from public.detections where scored_at < now() - interval '14 days';
