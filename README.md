# Raw results of 29 December 2026

One archive in 18 parts: raw measurements, server logs, prompts and run logs of the revision experiments, and the complete expert recording
(gpt-oss-20b and Qwen3-30B-A3B). The code and reports are on the branch `MoE_Cost_Modeling_revision`. This branch holds data only.

Join the parts and unpack (Linux, Mac):

    sha256sum -c SHA256SUMS                     # Mac: shasum -a 256 -c SHA256SUMS
    cat raw_results_2026-12-29_public.tar.gz.part* > raw_results_2026-12-29_public.tar.gz
    tar -xzf raw_results_2026-12-29_public.tar.gz

Windows (cmd): `copy /b raw_results_2026-12-29_public.tar.gz.part* raw_results_2026-12-29_public.tar.gz`

sha256 of the joined file: `f3ff04b231cd418280c8ef12c1c87fa4f05a9489a33dbb7d13b23e6e1177e0e7`

Download only this branch: `git clone --single-branch --depth 1 -b raw_results_2026-12-29 https://github.com/farhoudjk/Spec_decode_adaptive`
