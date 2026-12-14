-- =====================================================================
-- Supabase schema for the radiator monitoring system
--
-- Run this in the Supabase dashboard: SQL Editor -> New query -> Run.
-- =====================================================================


-- ---------------------------------------------------------------------
-- 1. The readings table
--
-- measured_at is the time the NODE took the reading, from its NTP clock.
-- received_at is the time the ROW reached the database.
--
-- Both are stored on purpose. If a node buffers readings during a network
-- outage and sends them later, the two differ, and only measured_at is
-- correct for the analysis. Keeping received_at also lets you measure how
-- long the pipeline is delayed, which is worth reporting in the test
-- chapter.
-- ---------------------------------------------------------------------

create table if not exists public.readings (
    id           bigint generated always as identity primary key,

    node_id      text             not null,   -- e.g. 'apt1_living_room'
    apartment    text             not null,   -- e.g. 'apt1'
    room         text             not null,   -- e.g. 'living_room'

    measured_at  timestamptz      not null,   -- node clock, UTC
    received_at  timestamptz      not null default now(),

    supply_c     double precision,            -- inlet pipe
    return_c     double precision,            -- outlet pipe
    room_c       double precision,            -- room air, null until fitted

    -- Postgres computes the cooling itself, so it can never disagree with
    -- the two temperatures it is derived from.
    delta_t      double precision
                 generated always as (supply_c - return_c) stored
);

-- Almost every query is "latest readings for one node", so index for that.
create index if not exists readings_node_time_idx
    on public.readings (node_id, measured_at desc);


-- ---------------------------------------------------------------------
-- 2. Row Level Security
--
-- The publishable key is compiled into the firmware, so treat it as
-- public: anyone holding a node can read it off the flash. RLS is what
-- limits the damage.
--
-- The policy below grants INSERT only. There is deliberately no SELECT,
-- UPDATE or DELETE policy for the anon role, so a leaked publishable key
-- lets someone add junk rows but not read your data or destroy it.
-- ---------------------------------------------------------------------

alter table public.readings enable row level security;

drop policy if exists "nodes may insert readings" on public.readings;

create policy "nodes may insert readings"
    on public.readings
    for insert
    to anon                -- the role a publishable key maps to
    with check (true);


-- ---------------------------------------------------------------------
-- 3. Sanity check
--
-- Run this after the first node has been posting for a few minutes.
-- ---------------------------------------------------------------------

-- select node_id,
--        count(*)                                   as rows,
--        min(measured_at)                           as first_seen,
--        max(measured_at)                           as last_seen,
--        round(avg(delta_t)::numeric, 2)            as avg_cooling,
--        round(avg(extract(epoch from received_at - measured_at))::numeric, 1)
--                                                   as avg_delay_seconds
-- from public.readings
-- group by node_id
-- order by node_id;


-- ---------------------------------------------------------------------
-- 4. Optional: a view that flags nodes which have gone quiet
--
-- This is requirement F10 implemented in the database rather than in the
-- application, which means every consumer sees the same definition of
-- "offline" instead of each one inventing its own.
-- ---------------------------------------------------------------------

create or replace view public.node_status as
select node_id,
       apartment,
       room,
       max(measured_at)                                   as last_reading,
       now() - max(measured_at)                           as age,
       (now() - max(measured_at)) > interval '5 minutes'  as is_stale
from public.readings
group by node_id, apartment, room;
