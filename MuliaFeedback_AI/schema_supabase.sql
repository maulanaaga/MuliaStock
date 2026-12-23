-- Jalankan di Supabase SQL Editor untuk membuat tabel penyimpanan online.
-- Gunakan SERVICE ROLE KEY hanya pada Streamlit server-side Secrets.
-- Jangan masukkan SERVICE ROLE KEY ke browser, JavaScript, atau GitHub.

create table if not exists public.feedbacks (
    id text primary key,
    created_at timestamptz not null default now(),
    service text not null,
    rating integer not null check (rating between 1 and 5),
    feedback text not null,
    sentiment text not null check (sentiment in ('Positif', 'Netral', 'Negatif')),
    sentiment_score double precision not null default 0,
    sentiment_source text not null,
    manual_label text null check (manual_label is null or manual_label in ('Positif', 'Netral', 'Negatif')),
    is_demo boolean not null default false
);

alter table public.feedbacks enable row level security;
-- Tidak dibuat policy untuk anon/authenticated. Aplikasi server memakai service role key
-- yang disimpan di Streamlit Secrets. Batasi akses ke dashboard dengan PIN admin.
