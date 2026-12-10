# Historical work plan

This document preserves the team's original proposal-stage milestones and responsibility assignments. For the current final deliverable and reproduction instructions, use the [root README](../README.md#setup--run). The [architecture](architecture.md) describes the implemented system, and the [development log](development-log.md) records completed work.

The original plan assigned owners using GitHub handles or member shorthand. Keep the full Canvas identity mapping in the private proposal.

## Course deadlines

All listed times are Central.

### November 1, 2026, 11:59 p.m. - Proposal

Submit a private PDF of at most three pages including references. Include the public repository link, architecture, training and evaluation plans, and member table. Owner: Yifei Yu.

### November 22, 2026, 11:59 p.m. - Progress

Submit a report of at most two pages excluding references. Show the current pipeline, loaded data, baseline results, an executed neural or integration attempt, and a dated development log. Owner: Xinyi Chen,Lynn Huang.

### December 6, 2026 - Review ready

Prepare the runnable repository, results, analysis, and presentation slides. Owner: Xiangyi Peng.

### December 7 or 9, 2026 - Demo

Deliver the assigned three-minute presentation. Owners: all members.

### December 9, 2026, 11:59 p.m. - Final

Submit the report and identify the repository version, reproducible results, and artifact access instructions. Owners: all members.

## Planned team checkpoints

The original plan called for a primary owner and date for each checkpoint, accounting for its dependencies:

- **Data access and splits:** verify the subset, check image-label matching, and save split manifests.
- **First baseline:** produce a reproducible run record and metrics.
- **Neural stage attempt:** execute training/adaptation or integration and record diagnostics before Progress.
- **Integration and fallback decision:** run the connected pipeline, test the main risk, and decide whether to use the fallback.

Together, these assignments should cover data/evaluation, neural stages, integration, and experiments.

## Proposal-stage decisions

- Define the substantive components and training plan.
- Choose a justified baseline, controlled comparison, metrics, and partitions.
- Agree on the differentiating feature's scope and record remaining questions.
- Confirm compute, storage, time budget, main risk, test/decision date, and fallback.
- Confirm repository visibility/access and course AI policy.
