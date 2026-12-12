# Serving deployment optimization

For an optimization request, use [.agents/skills/serving-optimization/SKILL.md](.agents/skills/serving-optimization/SKILL.md). The requesting Agent runs the workflow in the same session. The CLI is its internal probe, trial and result interface.

For Claude Code E2E acceptance, start a fresh session without resume. Its first action is to run scripts/update-claude.sh and verify the revision, resolved project-local Skill and fingerprints. Load the refreshed Skill, then use a fresh run directory. Only open the next stage after the current handoff. Verify cleanup after the last measurement.
