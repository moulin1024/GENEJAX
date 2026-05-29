# XProf Agent Workflow

This directory contains a non-visual profiling workflow for GeneJAX.

The goal of the hint file is not merely to classify trace events.  Its job is
to encode source-code knowledge and human priors so that raw trace processing
can produce optimization hypotheses: likely bottlenecks, supporting evidence,
confidence, and concrete follow-up experiments.

The intended loop is:

1. An agent scans source code plus optional human prior notes and writes a
   structured hint file.
2. A Python trace processor uses that hint file to extract targeted facts from
   raw XProf `*.xplane.pb` traces.
3. The trace processor emits optimization-oriented Markdown reports.
4. The agent reads those reports and proposes the next performance experiments.

## Generate Hints

```bash
python tools/xprof_agent/generate_hints.py \
  --source-root src/genejax \
  --human-prior docs/profile_prior.md \
  --output /tmp/genejax_profile_hints.json
```

`--human-prior` is optional. It can be a Markdown/text file or a JSON file.

## Process A Raw Trace

```bash
python tools/xprof_agent/run_workflow.py /path/to/profile_session_or_host.xplane.pb \
  --hints /tmp/genejax_profile_hints.json \
  --out-dir /tmp/genejax_agent_report \
  --top 30
```

The input can be either a single trace file or a profiler session directory.
Session directories are searched for `*.xplane.pb` first.

When `genejax.profile` is run with `--xprof-trace-dir`, it also emits XLA dumps
under `<trace-dir>/xla_dump` by default. Pass that directory to the workflow to
map GPU `command_buffer_*` events back to HLO/source metadata:

```bash
python tools/xprof_agent/run_workflow.py /path/to/profile_session \
  --hints /tmp/genejax_profile_hints.json \
  --out-dir /tmp/genejax_agent_report \
  --xla-dump-dir /path/to/profile_session/xla_dump \
  --top 50
```

## Agent Reading Order

1. `00_agent_brief.md` for ranked optimization hypotheses.
2. `01_hinted_findings.md` for evidence and suggested experiments.
3. `03_hlo_hotspots.md` for raw HLO/module support.
4. `04_semantic_reconstruction.md` for physics attribution.

JSON sidecars are written for programmatic follow-up.
